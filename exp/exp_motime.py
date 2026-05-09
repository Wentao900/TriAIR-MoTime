import os
import time

import numpy as np
import torch
import torch.nn as nn
from torch import optim

from data_provider.data_factory import data_provider
from exp.exp_basic import Exp_Basic
from utils.motime_metrics import compute_metrics
from utils.tools import EarlyStopping, adjust_learning_rate


class Exp_MoTime(Exp_Basic):
    def __init__(self, args):
        super(Exp_MoTime, self).__init__(args)

    def _build_model(self):
        model = self.model_dict[self.args.model](self.args).float()
        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)
        return model

    def _get_data(self, flag):
        data_set, data_loader = data_provider(self.args, flag)
        return data_set, data_loader

    def _select_optimizer(self):
        return optim.Adam(self.model.parameters(), lr=self.args.learning_rate)

    def _select_criterion(self):
        return nn.MSELoss()

    def _move_batch(self, batch):
        out = {}
        for k, v in batch.items():
            if torch.is_tensor(v):
                out[k] = v.to(self.device)
            else:
                out[k] = v
        return out

    def _forward(self, batch):
        x_ts = batch["x_ts"]
        y = batch["y"]

        if self.args.stage == 1:
            outputs = self.model(x_ts, None, y, None)
            return {"y_hat": outputs[:, -self.args.pred_len:, :]}

        out = self.model(
            x_ts=x_ts,
            y=y,
            img_feat=batch["img_feat"],
            txt_feat=batch["txt_feat"],
            meta_feat=batch["meta_feat"],
            a_v=batch["a_v"],
            a_m=batch["a_m"],
            hist_mask=batch.get("hist_mask"),
            hist_len=batch.get("hist_len"),
            ts_scale=batch.get("ts_scale"),
        )

        if isinstance(out, dict):
            return out
        return {"y_hat": out[:, -self.args.pred_len:, :]}

    def _compute_loss(self, out, batch, criterion):
        y_hat = out["y_hat"]
        loss = criterion(y_hat, batch["y"])

        if self.args.stage >= 3 and "residual" in out and "y_base" in out:
            target = batch["y"] - out["y_base"].detach()
            w = ((batch["a_v"] + batch["a_m"]) / 2.0).clamp(min=0.1)
            w = w.unsqueeze(-1).unsqueeze(-1)
            loss_res = (w * (out["residual"] - target) ** 2).mean()
            loss = loss + self.args.res_alpha * loss_res

        if self.args.stage >= 4 and "entropy" in out:
            loss = loss - self.args.route_beta * out["entropy"]

        if self.args.stage >= 4 and "load_balance" in out:
            loss = loss + self.args.gamma_lb * out["load_balance"]

        return loss

    def vali(self, vali_loader, criterion):
        losses = []
        self.model.eval()
        with torch.no_grad():
            for batch in vali_loader:
                batch = self._move_batch(batch)
                out = self._forward(batch)
                loss = self._compute_loss(out, batch, criterion)
                losses.append(loss.item())
        self.model.train()
        return float(np.mean(losses)) if losses else 0.0

    def train(self, setting):
        _, train_loader = self._get_data(flag="train")
        _, val_loader = self._get_data(flag="val")
        _, test_loader = self._get_data(flag="test")

        path = os.path.join(self.args.checkpoints, setting)
        if not os.path.exists(path):
            os.makedirs(path)

        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)
        model_optim = self._select_optimizer()
        criterion = self._select_criterion()

        for epoch in range(self.args.train_epochs):
            train_loss = []
            self.model.train()
            epoch_time = time.time()

            for i, batch in enumerate(train_loader):
                model_optim.zero_grad()
                batch = self._move_batch(batch)

                out = self._forward(batch)
                loss = self._compute_loss(out, batch, criterion)
                train_loss.append(loss.item())

                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                model_optim.step()

                if (i + 1) % 100 == 0:
                    print(f"\titers: {i + 1}, epoch: {epoch + 1} | loss: {loss.item():.7f}")

            train_loss = float(np.mean(train_loss)) if train_loss else 0.0
            vali_loss = self.vali(val_loader, criterion)
            test_loss = self.vali(test_loader, criterion)

            print(
                f"Epoch: {epoch + 1}, Steps: {len(train_loader)} | "
                f"Train Loss: {train_loss:.7f} Vali Loss: {vali_loss:.7f} Test Loss: {test_loss:.7f} | "
                f"Time: {time.time() - epoch_time:.1f}s"
            )

            early_stopping(vali_loss, self.model, path)
            if early_stopping.early_stop:
                print("Early stopping")
                break

            adjust_learning_rate(model_optim, epoch + 1, self.args)

        best_model_path = os.path.join(path, "checkpoint.pth")
        self.model.load_state_dict(torch.load(best_model_path, map_location=self.device))
        return self.model

    def test(self, setting, test=0):
        test_data, test_loader = self._get_data(flag="test")
        if test:
            print("loading model")
            self.model.load_state_dict(torch.load(os.path.join(self.args.checkpoints, setting, "checkpoint.pth"), map_location=self.device))

        preds = []
        trues = []

        self.model.eval()
        with torch.no_grad():
            for batch in test_loader:
                batch = self._move_batch(batch)
                out = self._forward(batch)
                preds.append(out["y_hat"].detach().cpu().numpy())
                trues.append(batch["y"].detach().cpu().numpy())

        preds = np.concatenate(preds, axis=0) if preds else np.zeros((0, self.args.pred_len, 1), dtype=np.float32)
        trues = np.concatenate(trues, axis=0) if trues else np.zeros((0, self.args.pred_len, 1), dtype=np.float32)

        if len(test_data) > 0:
            mu = test_data.stats["mu"]
            sigma = test_data.stats["sigma"]
            preds_orig = np.expm1(preds * sigma + mu).clip(min=0)
            trues_orig = np.expm1(trues * sigma + mu).clip(min=0)
            metrics = compute_metrics(trues_orig, preds_orig)
        else:
            metrics = {"mse": 0.0, "mae": 0.0, "wape": 0.0, "smape": 0.0}

        print(f"mse:{metrics['mse']}, mae:{metrics['mae']}, wape:{metrics['wape']}, smape:{metrics['smape']}")

        folder_path = "./results/" + setting + "/"
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        np.save(folder_path + "pred.npy", preds)
        np.save(folder_path + "true.npy", trues)
        np.save(folder_path + "metrics.npy", np.array([metrics["mae"], metrics["mse"], metrics["wape"], metrics["smape"]]))

        return metrics
