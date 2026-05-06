import torch
import torch.nn.functional as F
from transformers import AutoImageProcessor, AutoModel
from PIL import Image


class DINO_Similarity:
    """
    A module to compute similarity between two images using the
    DINOv3 [CLS] token (global embedding) and cosine similarity.
    """
    
    def __init__(self, model_name="facebook/dinov2-base", device=None):
        """
        Initializes the model and image processor.

        :param model_name: The Hugging Face model ID.
        :param device: "cuda", "cpu", or None (auto-detect).
        """
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.processor = AutoImageProcessor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()
        print(f"Loaded DINO_Similarity({model_name}) on {self.device}")

    def _load_image(self, image_input):
        """
        Internal helper to load an image from a path or PIL object.
        """
        if isinstance(image_input, str):
            image = Image.open(image_input)
        elif isinstance(image_input, Image.Image):
            image = image_input
        else:
            raise TypeError("Input must be a PIL.Image or a file path (str).")

        if image.mode != "RGB":
            image = image.convert("RGB")
        return image

    @torch.no_grad()
    def get_embedding(self, image_input):
        """
        Extracts the [CLS] token embedding from a single image.

        :param image_input: A PIL.Image object or a file path (str).
        :return: A normalized 1D feature tensor.
        """
        image = self._load_image(image_input)
        
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        outputs = self.model(**inputs)
        embedding = outputs.last_hidden_state[:, 0]
        embedding = F.normalize(embedding, p=2, dim=1)
        
        return embedding

    def compare(self, image_input_1, image_input_2):
        """
        Computes the cosine similarity between two images.

        :param image_input_1: First image (PIL.Image or path).
        :param image_input_2: Second image (PIL.Image or path).
        :return: A similarity score (float) between -1.0 and 1.0.
        """
        emb1 = self.get_embedding(image_input_1)
        emb2 = self.get_embedding(image_input_2)
        similarity = F.cosine_similarity(emb1, emb2, dim=1)
        
        return similarity.item()