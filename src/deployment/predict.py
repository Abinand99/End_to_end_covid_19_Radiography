import torch
import torch.nn.functional as F
from PIL import Image

def predict_image(image_path, model, transform, class_names, device):
    model.eval()
    image = Image.open(image_path).convert('RGB')
    
    if transform:
        image = transform(image).unsqueeze(0)
    
    image = image.to(device)
    with torch.no_grad():
        output = model(image)
        probabilities = F.softmax(output, dim=1)
        confidence, predicted = torch.max(probabilities, 1)
    
    return class_names[predicted.item()], confidence.item()
def load_model(model_path, model_class, num_classes, device, **kwargs):

    model = model_class(num_classes=num_classes, **kwargs)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    return model