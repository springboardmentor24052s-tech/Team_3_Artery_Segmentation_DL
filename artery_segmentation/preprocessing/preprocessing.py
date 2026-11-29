import cv2
import numpy as np


class ImagePreprocessor:

    def __init__(self, image_size=(256, 256)):
        self.image_size = image_size

    # 1. Resize image
    def resize_image(self, image):

        resized = cv2.resize(
            image,
            self.image_size,
            interpolation=cv2.INTER_LINEAR
        )

        return resized

    # 2. Normalize image intensity
    def normalize_image(self, image):

        image = image.astype(np.float32)

        lower = np.percentile(image, 1)
        upper = np.percentile(image, 99)

        if upper <= lower:
            return np.zeros_like(image, dtype=np.float32)

        image = np.clip(image, lower, upper)

        image = (image - lower) / (upper - lower)

        return image.astype(np.float32)

    # 3. Reduce image noise
    def remove_noise(self, image):

        image = np.clip(image * 255, 0, 255).astype(np.uint8)

        denoised = cv2.medianBlur(image, 3)

        return denoised.astype(np.float32) / 255.0

    # 4. Preprocess segmentation mask
    def preprocess_mask(self, mask, binary=True):

        mask = self.resize_image_mask(mask)

        if binary:
            mask = (mask > 0).astype(np.float32)
        else:
            mask = mask.astype(np.int64)

        return mask

    # Resize mask without changing label values
    def resize_image_mask(self, mask):

        resized = cv2.resize(
            mask,
            self.image_size,
            interpolation=cv2.INTER_NEAREST
        )

        return resized

    # 5. Complete image preprocessing
    def preprocess_image(self, image):

        # Convert color image to grayscale
        if image.ndim == 3:
            if image.shape[-1] == 3:
                image = cv2.cvtColor(
                    image, cv2.COLOR_BGR2GRAY
                )
            elif image.shape[-1] == 4:
                image = cv2.cvtColor(
                    image, cv2.COLOR_BGRA2GRAY
                )
            else:
                raise ValueError(
                    "Unsupported image channel format"
                )

        resized = self.resize_image(image)

        normalized = self.normalize_image(resized)

        denoised = self.remove_noise(normalized)

        # Add channel dimension for PyTorch
        processed = np.expand_dims(denoised, axis=0)

        return processed.astype(np.float32)

    # Process an image-mask pair
    def preprocess_pair(self, image, mask, binary=True):

        processed_image = self.preprocess_image(image)

        processed_mask = self.preprocess_mask(
            mask, binary=binary
        )

        return processed_image, processed_mask
