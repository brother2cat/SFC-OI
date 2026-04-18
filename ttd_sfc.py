from torch.utils.data import DataLoader
import torch.nn as nn
import sys
import os
import yaml
import json
import csv
import time
import copy
import torch
import random
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, roc_curve
import numpy as np
from tqdm import tqdm

sys.path.append('../')
from global_param import *

os.chdir(global_path)
from defense.base import defense
from models.get_model import get_model
from utils.path_check import path_check
from utils.args_check import get_optimizer
from utils.dataset_wrapper import dataset_wrapper_with_transform
from utils.defense_utils.ttd_utils import *


class FSCOIDetector:
    def __init__(self, model, num_samples=32, alpha_min=0.1, alpha_max=0.6, device='cpu'):
       
        self.model = model.to(device)
        self.num_samples = num_samples
        self.alpha_min = alpha_min
        self.alpha_max = alpha_max
        self.device = device

    @torch.no_grad()
    def analyze_sample(self, x):
        self.model.eval()

        out_orig = self.model(x)
        base_pred_class = out_orig.argmax(dim=1).item()

        alphas = torch.linspace(self.alpha_min, self.alpha_max, steps=self.num_samples, device=self.device)
        alphas = alphas.view(-1, 1, 1, 1)

        x_rep = x.repeat(self.num_samples, 1, 1, 1)
        noise = torch.randn_like(x_rep)

        x_perturbed = (1 - alphas) * x_rep + alphas * noise

        out_perturbed = self.model(x_perturbed)
        perturbed_probs = F.softmax(out_perturbed, dim=1)[:, base_pred_class]

        prob_mean = perturbed_probs.mean().item()

        return prob_mean

    def compute_anomaly_score(self, prob_mean):
        return prob_mean



class ttd(defense):
    def __init__(self, attack_yaml_path, defense_yaml_path, save_folder_path):
        super(ttd, self).__init__(attack_yaml_path)
        if self.args.defense_yaml_path is None:
            pass
        else:
            defense_yaml_path = self.args.defense_yaml_path
        with open(defense_yaml_path, 'r') as f:
            df_defaults = yaml.safe_load(f)
        self.args.__dict__.update({k: v for k, v in df_defaults.items() if v is not None and
                                   (k not in self.args.__dict__ or self.args.__dict__[k] is None)})

        # load backdoor data
        if self.args.defense_save_folder_path is None:
            pass
        else:
            save_folder_path = self.args.defense_save_folder_path
        self.save_folder = save_folder_path

        self.backdoor_prepare()

        self.bd_train_dataset_with_transform = dataset_wrapper_with_transform(
            self.bd_train_dataset_wo_transform,
            self.clean_train_image_transform)
        self.train_dataloader = None

        self.bd_test_dataset_with_transform = dataset_wrapper_with_transform(
            self.bd_test_dataset_wo_transform,
            self.clean_test_image_transform)
        # data_all_length = len(self.bd_test_dataset_with_transform)
        # rand_idx = random.sample(range(data_all_length), int(data_all_length * 0.01))
        # self.bd_test_dataset_with_transform.subset(rand_idx)
        self.clean_test_dataset_with_transform = dataset_wrapper_with_transform(
            self.clean_test_dataset_wo_transform,
            self.clean_test_image_transform)
        # data_all_length = len(self.clean_test_dataset_with_transform)
        # rand_idx = random.sample(range(data_all_length), int(data_all_length * 0.01))
        # self.clean_test_dataset_with_transform.subset(rand_idx)
        self.mix_test_dataloader = MixTestDataset(self.clean_test_dataset_with_transform,
                                                  self.bd_test_dataset_with_transform)

    def run_fsc_oi_detection(self):
        self.logger.info("🚀 Initialize FSC-OI")

        detector = FSCOIDetector(
            model=self.bd_model,
            num_samples=32, 
            alpha_min=0.1,
            alpha_max=0.6,        
            device=self.device
        )

        test_loader = DataLoader(self.mix_test_dataloader, batch_size=1, shuffle=False)
        anomaly_scores = []
        ground_truths = []

        self.logger.info("⏳ Analyze...")
        for idx, (x, target, backdoor_flag) in enumerate(test_loader):
            x = x.to(detector.device)

            prob_mean = detector.analyze_sample(x)

            score = detector.compute_anomaly_score(prob_mean)
            anomaly_scores.append(score)

            flag_value = backdoor_flag.item() if isinstance(backdoor_flag, torch.Tensor) else backdoor_flag
            ground_truths.append(flag_value)

            # if idx % 20 == 0:
            #     self.logger.info(
            #         f"Sample {idx}: Prob Mean = {prob_mean:.4f}, "
            #         f"Anomaly Score = {score:.4f}, True Flag = {flag_value}")

        anomaly_scores = np.array(anomaly_scores)
        ground_truths = np.array(ground_truths)

        auroc = roc_auc_score(ground_truths, anomaly_scores)
        fpr, tpr, thresholds = roc_curve(ground_truths, anomaly_scores)

        P = np.sum(ground_truths == 1)
        N = np.sum(ground_truths == 0)

        accuracies = (tpr * P + (1 - fpr) * N) / (P + N)
        best_acc = np.max(accuracies)
        best_threshold = thresholds[np.argmax(accuracies)]

        malicious_indices = np.where(anomaly_scores > best_threshold)[0]

        fixed_thresh = 0.7
        fixed_preds = (anomaly_scores > fixed_thresh).astype(int)
        fixed_acc = np.mean(fixed_preds == ground_truths)

        self.logger.info("-" * 50)
        self.logger.info(f"✅ Samples num: {len(test_loader)}")
        self.logger.info(f"📊 Metric")
        self.logger.info(f"   - AUROC : {auroc:.4f}")
        self.logger.info(f"   - Best acc : {best_acc:.4f} (tau = {best_threshold:.4f})")
        self.logger.info(f"   - threshold acc : {fixed_acc:.4f} tau = 0.7")
        self.logger.info("-" * 50)

        return anomaly_scores, malicious_indices, auroc, best_acc, fixed_acc

    def __del__(self):
        for handler in self.logger.handlers[:]:
            self.logger.removeHandler(handler)
            handler.close()


if __name__ == '__main__':
    start_time = time.time()
    a = ttd(attack_yaml_path="",
            defense_yaml_path="",
            save_folder_path="")
    a.logger.info("The Effectiveness against BadNet")
    a.run_fsc_oi_detection()
    time_used = time.time() - start_time
    max_allocated = torch.cuda.max_memory_allocated(a.device)
    gpu_memory = max_allocated / 1024 ** 2
    a.logger.info(f"time: {time_used:.2f}s, GPU memory: {max_allocated / 1024 ** 2} MB")
    a.logger.info("++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++")
    del a

    a = ttd(attack_yaml_path="",
            defense_yaml_path="",
            save_folder_path="")
    a.logger.info("The Effectiveness against Ftrojan")
    a.run_fsc_oi_detection()
    a.logger.info("++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++")
    del a

    a = ttd(attack_yaml_path="",
            defense_yaml_path="",
            save_folder_path="")
    a.logger.info("The Effectiveness against Color")
    a.run_fsc_oi_detection()
    a.logger.info("++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++")
    del a

    a = ttd(attack_yaml_path="",
            defense_yaml_path="",
            save_folder_path="")
    a.logger.info("The Effectiveness against Peril")
    a.run_fsc_oi_detection()
    a.logger.info("++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++")
    del a

    a = ttd(attack_yaml_path="",
            defense_yaml_path="",
            save_folder_path="")
    a.logger.info("The Effectiveness against Clean-label attack")
    a.run_fsc_oi_detection()
    a.logger.info("++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++")
    del a
