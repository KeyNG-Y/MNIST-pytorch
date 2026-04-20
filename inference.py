import torch
import argparse
from PIL import Image
import torchvision.transforms as transforms
from model import ConvNet, ResNetMNIST


def preprocess_image(image_path, invert=True):
    img = Image.open(image_path).convert('L')
    preprocess = transforms.Compose([
        transforms.Resize((28, 28)),
        transforms.ToTensor(),
    ])
    img_tensor = preprocess(img)
    
    if invert:
        img_tensor = 1.0 - img_tensor
    
    return img_tensor.unsqueeze(0)


def predict_single_image(model, image_tensor, device):
    model.eval()
    with torch.no_grad():
        image_tensor = image_tensor.to(device)
        outputs = model(image_tensor)
        _, predicted = torch.max(outputs.data, 1)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        top_prob, top_class = probabilities.topk(5, dim=1)
    return predicted.item(), top_prob.squeeze().tolist(), top_class.squeeze().tolist()


def main():
    parser = argparse.ArgumentParser(description='MNIST手写数字识别推理脚本')
    parser.add_argument('--model', type=str, default='ResNet', choices=['CNN', 'ResNet'],
                        help='模型类型: CNN 或 ResNet (默认: ResNet)')
    parser.add_argument('--weights', type=str, required=True,
                        help='模型权重文件路径 (如: ./ResNet_20.ckpt)')
    parser.add_argument('--image', type=str, required=True,
                        help='待预测的图片路径')
    parser.add_argument('--no-invert', action='store_true',
                        help='不反转图片颜色（默认会反转，适用于白底黑字的图片）')
    parser.add_argument('--device', type=str, default=None,
                        help='计算设备: cuda 或 cpu (默认: 自动选择)')
    
    args = parser.parse_args()
    
    if args.device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    
    num_classes = 10
    
    print(f'使用设备: {device}')
    print(f'加载模型: {args.model}')
    print(f'模型权重: {args.weights}')
    print(f'待预测图片: {args.image}')
    
    if args.model == 'CNN':
        model = ConvNet(num_classes).to(device)
    elif args.model == 'ResNet':
        model = ResNetMNIST(num_classes).to(device)
    else:
        raise ValueError(f'不支持的模型类型: {args.model}')
    
    model.load_state_dict(torch.load(args.weights, map_location=device))
    print('模型加载成功！')
    
    print('预处理图片...')
    image_tensor = preprocess_image(args.image, invert=not args.no_invert)
    
    print('进行预测...')
    predicted, top_probs, top_classes = predict_single_image(model, image_tensor, device)
    
    print('\n' + '='*50)
    print(f'预测结果: {predicted}')
    print('\nTop 5 预测概率:')
    for i, (cls, prob) in enumerate(zip(top_classes, top_probs)):
        print(f'  第{i+1}名: 数字 {cls}, 概率: {prob*100:.2f}%')
    print('='*50 + '\n')
    
    return predicted


if __name__ == '__main__':
    main()
