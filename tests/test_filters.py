import unittest

import numpy as np

import image_filters as filters


class AddedFilterTests(unittest.TestCase):
    def setUp(self):
        self.gray = np.tile(np.linspace(24, 96, 64, dtype=np.uint8), (64, 1))
        self.rgb = np.repeat(self.gray[..., None], 3, axis=2)
        self.step = self.rgb.copy()
        self.step[:, 32:] = 180

    def test_contrast_stretch_expands_intensity_range(self):
        result = filters.apply_filter(self.rgb, "contrast", {"clip_percent": 0})

        self.assertEqual(result.shape, self.rgb.shape)
        self.assertEqual(int(result.min()), 0)
        self.assertEqual(int(result.max()), 255)

    def test_histogram_equalization_handles_constant_and_spread_images(self):
        equalized = filters.apply_filter(self.rgb, "histogram_equalization")
        constant = np.full((16, 16, 3), 80, dtype=np.uint8)
        unchanged = filters.histogram_equalization(constant)

        self.assertEqual(int(equalized.min()), 0)
        self.assertEqual(int(equalized.max()), 255)
        np.testing.assert_array_equal(unchanged, constant)

    def test_frequency_filters_preserve_shape_and_constant_lowpass(self):
        constant = np.full((32, 40, 3), 100, dtype=np.uint8)
        names = (
            "frequency_ideal_lowpass",
            "frequency_gaussian_lowpass",
            "frequency_butterworth_lowpass",
            "frequency_ideal_highpass",
            "frequency_gaussian_highpass",
            "sharpen_butterworth_highpass",
        )
        for name in names:
            with self.subTest(filter=name):
                result = filters.apply_filter(constant, name, {"cutoff": 8})
                self.assertEqual(result.shape, constant.shape)
                self.assertEqual(result.dtype, np.uint8)
        np.testing.assert_array_equal(
            filters.frequency_ideal_lowpass(constant, cutoff=8), constant)
        np.testing.assert_array_equal(
            filters.frequency_butterworth_lowpass(constant, cutoff=8), constant)
        np.testing.assert_array_equal(
            filters.sharpen_butterworth_highpass(constant, cutoff=8), constant)

    def test_laplacian_and_highpass_reveal_image_edges(self):
        laplacian = filters.apply_filter(self.step, "laplacian")
        highpass = filters.apply_filter(
            self.step, "frequency_gaussian_highpass", {"cutoff": 4})

        self.assertEqual(laplacian.shape, self.step.shape)
        self.assertEqual(highpass.shape, self.step.shape)
        self.assertGreater(int(laplacian.max()), 0)
        self.assertGreater(int(highpass.max()), 0)

    def test_butterworth_sharpening_increases_edge_contrast(self):
        original_span = int(self.step.max()) - int(self.step.min())
        sharpened = filters.apply_filter(
            self.step, "sharpen_butterworth_highpass",
            {"cutoff": 4, "order": 2, "amount": 1.5})

        self.assertEqual(sharpened.shape, self.step.shape)
        self.assertGreater(int(sharpened.max()) - int(sharpened.min()), original_span)


if __name__ == "__main__":
    unittest.main()
