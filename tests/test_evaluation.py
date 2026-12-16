"""
test_evaluation.py — Unit test untuk modul evaluasi anotasi manual (IoU, Dice, MAE).

Menguji:
- IoU dengan tumpang tindih sempurna (1.0), sebagian, dan nol (0.0)
- Koefisien Dice dengan kasus normal dan kasus batas
- Kasus khusus: kedua masker kosong (IoU = 1.0, Dice = 1.0)
- Kasus khusus: salah satu masker kosong (IoU = 0.0, Dice = 0.0)
- Perhitungan MAE persentase dalam poin persentase
"""

import pytest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.evaluation import (
    calculate_iou,
    calculate_dice,
    evaluate_single_image,
    calculate_batch_mae,
)


class TestIoUAndDice:
    """Test metrik IoU dan Dice."""

    def test_perfect_overlap(self):
        """Masker identik harus menghasilkan IoU = 1.0 dan Dice = 1.0."""
        mask = np.zeros((100, 100), dtype=np.uint8)
        mask[20:80, 20:80] = 255

        iou = calculate_iou(mask, mask)
        dice = calculate_dice(mask, mask)

        assert iou == 1.0
        assert dice == 1.0

    def test_no_overlap(self):
        """Dua masker terpisah tanpa irisan harus menghasilkan IoU = 0.0 dan Dice = 0.0."""
        mask1 = np.zeros((100, 100), dtype=np.uint8)
        mask1[0:20, 0:20] = 255

        mask2 = np.zeros((100, 100), dtype=np.uint8)
        mask2[50:70, 50:70] = 255

        iou = calculate_iou(mask1, mask2)
        dice = calculate_dice(mask1, mask2)

        assert iou == 0.0
        assert dice == 0.0

    def test_both_empty_masks_special_case(self):
        """
        Kasus khusus PRD §11.2:
        Jika kedua masker sama-sama kosong (misal daun kontrol tanpa kerusakan),
        skor ditetapkan 1.0.
        """
        empty1 = np.zeros((100, 100), dtype=np.uint8)
        empty2 = np.zeros((100, 100), dtype=np.uint8)

        iou = calculate_iou(empty1, empty2)
        dice = calculate_dice(empty1, empty2)

        assert iou == 1.0
        assert dice == 1.0

    def test_one_empty_one_non_empty(self):
        """Jika salah satu kosong dan yang lain ada isi, skor harus 0.0."""
        empty = np.zeros((100, 100), dtype=np.uint8)
        non_empty = np.zeros((100, 100), dtype=np.uint8)
        non_empty[10:30, 10:30] = 255

        assert calculate_iou(empty, non_empty) == 0.0
        assert calculate_dice(empty, non_empty) == 0.0

    def test_partial_overlap_calculation(self):
        """
        Uji nilai eksak:
        A: 10x10 = 100 px [0:10, 0:10]
        B: 10x10 = 100 px [0:10, 5:15]
        Irisan: 10x5 = 50 px [0:10, 5:10]
        Gabungan: 10x15 = 150 px
        IoU = 50 / 150 = 1/3 ~ 0.3333
        Dice = (2 * 50) / (100 + 100) = 100 / 200 = 0.5
        """
        mask_a = np.zeros((20, 20), dtype=np.uint8)
        mask_a[0:10, 0:10] = 255

        mask_b = np.zeros((20, 20), dtype=np.uint8)
        mask_b[0:10, 5:15] = 255

        iou = calculate_iou(mask_a, mask_b)
        dice = calculate_dice(mask_a, mask_b)

        assert abs(iou - (1.0 / 3.0)) < 1e-4
        assert abs(dice - 0.5) < 1e-4


class TestEvaluateSingleImageAndMAE:
    """Test evaluasi lengkap dan MAE."""

    def test_evaluate_single_image(self):
        pred_leaf = np.full((100, 100), 255, dtype=np.uint8)
        gt_leaf = np.full((100, 100), 255, dtype=np.uint8)

        pred_damage = np.zeros((100, 100), dtype=np.uint8)
        pred_damage[0:20, 0:50] = 255  # 1,000 px -> 10%
        gt_damage = np.zeros((100, 100), dtype=np.uint8)
        gt_damage[0:20, 0:60] = 255    # 1,200 px -> 12%

        res = evaluate_single_image(
            pred_leaf_mask=pred_leaf,
            pred_damage_mask=pred_damage,
            gt_leaf_mask=gt_leaf,
            gt_damage_mask=gt_damage,
            pred_percentage=10.0,
        )

        assert res["leaf_iou"] == 1.0
        assert res["manual_percentage"] == 12.0
        assert res["absolute_error"] == 2.0

    def test_calculate_batch_mae(self):
        errors = [1.5, 2.5, 5.0]
        mae = calculate_batch_mae(errors)
        assert mae == 3.0

    def test_calculate_batch_mae_with_none(self):
        errors = [2.0, None, 4.0]
        mae = calculate_batch_mae(errors)
        assert mae == 3.0

