from torchvision import transforms

def get_transforms(config):
    train_transform = transforms.Compose([
        transforms.Resize(config['transforms']['train']['resize']),
        transforms.RandomHorizontalFlip(config['transforms']['train']['random_horizontal_flip']),
        transforms.RandomRotation(config['transforms']['train']['random_rotation']),
        transforms.ColorJitter(
            brightness=config['transforms']['train']['color_jitter']['brightness'],
            contrast=config['transforms']['train']['color_jitter']['contrast'],
            saturation=config['transforms']['train']['color_jitter']['saturation']
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=config['transforms']['train']['normalize']['mean'],
            std=config['transforms']['train']['normalize']['std']
        )
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize(config['transforms']['val']['resize']),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=config['transforms']['val']['normalize']['mean'],
            std=config['transforms']['val']['normalize']['std']
        )
    ])
    
    return train_transform, val_transform        