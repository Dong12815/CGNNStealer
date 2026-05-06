import torch as th
import torch.nn as nn
import torch.nn.functional as F
from utils.attack_util import setup_seed
import pickle
import random
import dgl
import numpy as np
from typing import Dict
from scipy import stats
import logging

class TargetModel(nn.Module):
    def __init__(self, args, target_model, device):
        super().__init__()
        setup_seed(args)
        self.device = device
        self.target_model = target_model
        self.defense_method = args.defense_method
        self.warning_count = 0
        self.adversary = False

        """
        目标模型为推理状态
        """
        self.target_model.eval() 

        self.defense_on = args.defense_on
        if self.defense_on:
            self.defense_initialization(args)

    def defense_initialization(self, args):
        if self.defense_method == 'my_detection':
            from defense_methods.active.my_detection import MyDetectionDetector
            self.detector = MyDetectionDetector(args, self.device)
        elif self.defense_method == 'seat':
            from defense_methods.active.seat import SeatDetector
            self.detector = SeatDetector(args, self.device)
        elif self.defense_method == 'fdinet':
            from defense_methods.active.fdinet import FdinetDetector
            self.detector = FdinetDetector(args, self.device)
        elif self.defense_method == 'prada':
            from defense_methods.active.prada import PradaDetector
            self.detector = PradaDetector(args)


    def detect(self, g, logits, embs):
        if self.defense_method == 'my_detection':
            is_attack = self.detector.detect(g, logits, embs)
        elif self.defense_method == 'prada':
            probs = th.softmax(logits, dim = 1)
            # print(probs)
            is_attack = self.detector.detect(g, probs)
        else:
            is_attack = self.detector.detect(g)
        if is_attack == 1:
            logging.info("-------Warning: The Model May Be under A Extraction Attack---------")
            self.warning_count += 1
        else:
            if self.warning_count > 0:
                self.warning_count -= 1
        print(self.warning_count)
        if self.warning_count > 4:
            self.adversary = True

    def forward(self, g, features, avoid_detection = False):
        y, embs = self.target_model(g, features)
        if self.defense_on:
            if self.adversary:
                # if not avoid_detection:
                #     self.detect(g.cpu(), y.detach(), embs.detach())                   
                logging.info("-------Error: The Model is under A Extraction Attack-------")
            else:
                if not avoid_detection:
                    self.detect(g.cpu(), y.detach(), embs.detach())                   
        return y, embs