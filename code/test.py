# -*- coding:utf-8 -*-
# 指定Python文件的编码格式为UTF-8，以支持中文字符。

import os
import torch
from torch.autograd import Variable
from net import MSCA_autoencoder
import utils
from args_fusion import args
import numpy as np
import time
from skimage import io
from skimage.filters import sobel
from skimage.measure import shannon_entropy

# 加载预训练模型的函数，返回加载的模型对象。
def load_model(path, deepsupervision):
    input_nc = 1  # 输入图像的通道数（1表示灰度图像）。
    output_nc = 1  # 输出图像的通道数（1表示灰度图像）。
    nb_filter = [32, 64, 128, 256, 208]  # 定义网络中的滤波器数量。
    
    # 实例化MSCA_autoencoder模型，并加载预训练参数。
    mef_model = MSCA_autoencoder(nb_filter, input_nc, output_nc, deepsupervision)
    mef_model.load_state_dict(torch.load(path))  # 加载模型权重参数。
    
    # 计算模型的参数数量。
    para = sum([np.prod(list(p.size())) for p in mef_model.parameters()])
    type_size = 4  # 假设每个参数占用4个字节。
    
    # 打印模型名称和参数总数（以百万为单位）。
    print('Model {} : params: {:4f}M'.format(mef_model._get_name(), para * type_size / 1000 / 1000))
    
    mef_model.eval()  # 设置模型为评估模式，不进行梯度计算。
    return mef_model


# 运行融合图像生成的主函数。
def run_demo(mef_model, infrared_path, visible_path, output_path_root, index):
    # 获取SPECT和MRI图像，并进行预处理。
    img_ir, h, w, c = utils.get_test_image(infrared_path)
    img_vi, h, w, c = utils.get_test_image(visible_path)

    if c == 1:  # 如果图像是单通道的灰度图像。
        img_ir = Variable(img_ir, requires_grad=False)  # 将SPECT图像转换为不可求导的Variable。
        img_vi = Variable(img_vi, requires_grad=False)  # 将MRI图像转换为不可求导的Variable。
        
        # 使用编码器对SPECT和MRI图像进行编码。
        en_r = mef_model.encoder(img_ir)
        en_v = mef_model.encoder(img_vi)
        
        # 对编码结果进行融合。
        f = mef_model.fusion(en_r, en_v)
        
        # 使用解码器对融合结果进行解码，生成融合图像。
        img_fusion_list = mef_model.decoder_eval(f)
    else:  # 如果图像有多个通道（例如RGB图像）。
        img_fusion_blocks = []
        for i in range(c):  # 对每个通道分别进行融合处理。
            img_vi_temp = img_vi[i]
            img_ir_temp = img_ir[i]
            img_vi_temp = Variable(img_vi_temp, requires_grad=False)
            img_ir_temp = Variable(img_ir_temp, requires_grad=False)
            
            # 对每个通道分别进行编码、融合和解码。
            en_r = mef_model.encoder(img_ir_temp)
            en_v = mef_model.encoder(img_vi_temp)
            f = mef_model.fusion(en_r, en_v)
            img_fusion_temp = mef_model.decoder_eval(f)
            
            img_fusion_blocks.append(img_fusion_temp)
        
        # 将各通道的融合结果重新组合为完整的图像。
        img_fusion_list = utils.recons_fusion_images(img_fusion_blocks, h, w)

    output_count = 0  # 计数输出的融合图像数量。
    for img_fusion in img_fusion_list:
        file_name = str(index) + '.png'  # 设置输出文件的名称。
        output_path = os.path.join(output_path_root, file_name)  # 设置输出路径。
        output_count += 1
        
        # 将融合图像保存到指定路径。
        utils.save_image_test(img_fusion, output_path)
        print(output_path)  # 打印输出图像的路径。
        #evaluate_fusion(infrared_path, visible_path, output_path)

# 主函数入口。
def main():
    path1 = "/qingmao/fusion/dataset/test_image/SPECTpng_Y"  # SPECT图像的路径。
    path2 = "/qingmao/fusion/dataset/test_image/MRIpng"  # MRI图像的路径。
    # path1 = "/qingmao/fusion/MSCA-MEF-master/fqw-test/test_imgs/over_Y"  # SPECT图像的路径。
    # path2 = "/qingmao/fusion/MSCA-MEF-master/fqw-test/test_imgs/under"  # MRI图像的路径。
    output_path = './outputs/'  # 设置输出文件夹路径。
    deepsupervision = False  # 是否使用深度监督训练模式。
    fusion_type = ['mean']  # 融合类型列表，当前只定义了均值融合。

    # 检查日志文件的目录是否存在，如果不存在则创建
    if not os.path.exists(output_path):
        os.makedirs(output_path)

    # 将 args_fusion 中的参数信息保存到 configs.yaml 文件中
    config_file_path = os.path.join(output_path, "configs.yaml")
    with open(config_file_path, 'w') as config_file:
        for arg in vars(args):
            config_file.write(f"{arg}: {getattr(args, arg)}\n")


    with torch.no_grad():  # 禁用梯度计算，节省内存和计算资源。
        model_path = args.model_deepsuper if deepsupervision else args.model_default  # 根据深度监督模式选择模型路径。
        model = load_model(model_path, deepsupervision)  # 加载模型。
        for j in range(1):  # 遍历不同的融合类型，这里只有一种。
            
            if not os.path.exists(output_path):
                os.mkdir(output_path)  # 如果输出文件夹不存在，则创建该文件夹。
            #f_type = fusion_type[j]  # 当前选择的融合类型。
            print('Processing......  ')
            start = time.time()  # 记录处理开始时间。

            # 自定义的排序函数，提取文件名中的数字部分并进行排序
            def extract_number(filename):
                return int(os.path.splitext(filename)[0])
            # 获取SPECT图像文件列表并按数字顺序排序。
            infrared_files = sorted(os.listdir(path1), key=extract_number)
            # 获取MRI图像文件列表并按数字顺序排序。
            visible_files = sorted(os.listdir(path2), key=extract_number)

            num_files = min(len(infrared_files), len(visible_files))  # 选择SPECT和MRI图像数量的最小值进行处理。
            for i in range(num_files):  # 逐一处理图像对。
                infrared_path = os.path.join(path1, infrared_files[i])  # 获取SPECT图像的完整路径。
                visible_path = os.path.join(path2, visible_files[i])  # 获取MRI图像的完整路径。
                run_demo(model, infrared_path, visible_path, output_path, i + 1)  # 执行融合图像生成并保存结果。
            end = time.time()  # 记录处理结束时间。
            time_cost = end - start  # 计算处理总时间。
            print('Time cost:', time_cost)  # 打印处理时间。
    print('Done......')

if __name__ == '__main__':
    main()  
