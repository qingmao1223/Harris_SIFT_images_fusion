# -*- coding:utf-8 -*-
# 导入所需的库和模块
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "2"  # 设置使用的GPU设备为1号

import sys
import time
import numpy as np
from tqdm import tqdm, trange  # 用于显示进度条
import scipy.io as scio  # 用于处理.mat格式的数据
import random
import torch
from torch.optim import Adam  # 使用Adam优化器
from torch.autograd import Variable  # 处理自动求导
import utils  # 自定义的工具函数
from net import MSCA_autoencoder  # 导入自定义的网络结构
from args_fusion import args  # 导入训练参数
import pytorch_msssim  # 用于计算SSIM损失
import logging  # 用于记录日志

# 检查日志文件的目录是否存在，如果不存在则创建
output_dir = os.path.dirname(args.output_dir)
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# 将 args_fusion 中的参数信息保存到 configs.yaml 文件中
config_file_path = os.path.join(output_dir, "configs.yaml")
with open(config_file_path, 'w') as config_file:
    for arg in vars(args):
        config_file.write(f"{arg}: {getattr(args, arg)}\n")

# 设置日志记录的格式和文件名
utils.setup_logging(os.path.join(args.output_dir, "training.log"), logging.INFO)
def check_and_create_dir(path):
    """检查路径是否存在，如果不存在则创建该路径"""
    if not os.path.exists(path):
        os.makedirs(path)

def main():
    """主函数，负责加载数据并启动训练"""
    # 获取原始图像路径列表
    original_imgs_path_ir = utils.list_images(args.dataset_ir)
    original_imgs_path_vi = utils.list_images(args.dataset_vi)

    for i in range(2, 3):  # 迭代训练不同的权重组合（这里假设权重组合为第2和3组）
        train(i, original_imgs_path_ir, original_imgs_path_vi)  # 启动训练

        
def train(i, original_imgs_path_ir, original_imgs_path_vi):
    """训练函数，执行一次完整的训练过程"""
    batch_size = args.batch_size  # 从参数中获取批量大小

    # 加载网络模型
    input_nc = 1  # 输入图像通道数为1
    output_nc = 1  # 输出图像通道数为1
    deepsupervision = False  # 是否使用深度监督
    nb_filter = [32, 64, 128, 256]  # 定义网络的过滤器数目

    mef_model = MSCA_autoencoder(nb_filter, input_nc, output_nc, deepsupervision)  # 实例化模型

    # 如果存在预训练模型，则加载
    if args.resume is not None:
        logging.info('Resuming, initializing using weight from {}.'.format(args.resume))
        mef_model.load_state_dict(torch.load(args.resume))
    #logging.info(mef_model)  # 记录模型结构
    optimizer = Adam(mef_model.parameters(), args.lr)  # 定义优化器
    mse_loss = torch.nn.MSELoss()  # 定义像素级损失函数
    ssim_loss = pytorch_msssim.msssim  # 定义SSIM损失函数

    # 如果使用CUDA，则将模型移动到GPU
    if args.cuda:
        mef_model.cuda()

    tbar = trange(args.epochs)  # 设置训练进度条
    logging.info('Start training.....')  # 记录训练开始日志

    # 初始化损失记录列表
    Loss_pixel = []
    Loss_ssim = []
    Loss_all = []
    count_loss = 0
    all_ssim_loss = 0.
    all_pixel_loss = 0.


    for e in tbar:
        logging.info('Epoch %d.....' % e)  # 记录当前epoch日志
        # 加载训练数据集，返回SPECT图像集和总批次数
        image_set_ir, batches = utils.load_dataset(original_imgs_path_ir, batch_size)
        image_set_vi, batches_vi = utils.load_dataset(original_imgs_path_vi, batch_size)
        mef_model.train()  # 设置模型为训练模式
        count = 0

        for batch in range(batches):
            # 获取当前批次的图像路径列表
            image_paths_ir = image_set_ir[batch * batch_size:(batch * batch_size + batch_size)]
            image_paths_vi = image_set_vi[batch * batch_size:(batch * batch_size + batch_size)]
            # 加载并预处理图像
            img_ir = utils.get_train_images_auto(image_paths_ir, height=args.HEIGHT, width=args.WIDTH, flag=False)
            img_vi = utils.get_train_images_auto(image_paths_vi, height=args.HEIGHT, width=args.WIDTH, flag=False)
            count += 1
            optimizer.zero_grad()  # 梯度清零
            img_ir = Variable(img_ir, requires_grad=False)
            img_vi = Variable(img_vi, requires_grad=False)
            if args.cuda:
                img_ir = img_ir.cuda()
                img_vi = img_vi.cuda()

            # 通过编码器获取特征
            en_ir = mef_model.encoder(img_ir)
            en_vi = mef_model.encoder(img_vi)


            # 对编码结果进行融合。
            f = mef_model.fusion(en_ir, en_vi)


            # 通过解码器生成融合图像
            outputs = mef_model.decoder_train(f)
            # 将原始图像克隆作为目标
            x_ir = Variable(img_ir.data.clone(), requires_grad=False)
            x_vi = Variable(img_vi.data.clone(), requires_grad=False)

            ssim_loss_value_ir = 0.  # 初始化SSIM损失
            ssim_loss_value_vi = 0.  
            pixel_loss_value_ir = 0.  # 初始化像素损失
            pixel_loss_value_vi = 0.

            # 计算每个输出的损失
            for output in outputs:
                pixel_loss_temp_ir = mse_loss(output, x_ir)  # 计算像素损失
                pixel_loss_temp_vi = mse_loss(output, x_vi)
                ssim_loss_temp_ir = ssim_loss(output, x_ir, normalize=True)  # 计算SSIM损失
                ssim_loss_temp_vi = ssim_loss(output, x_vi, normalize=True)
                ssim_loss_value_ir += (1 - ssim_loss_temp_ir)
                ssim_loss_value_vi += (1 - ssim_loss_temp_vi)
                pixel_loss_value_ir += pixel_loss_temp_ir
                pixel_loss_value_vi += pixel_loss_temp_vi

            ssim_loss_value = (ssim_loss_value_ir + ssim_loss_value_vi)/len(outputs)  # 平均SSIM损失
            pixel_loss_value = (pixel_loss_value_ir + pixel_loss_value_vi)/len(outputs)  # 平均像素损失



            # 计算总损失并反向传播
            total_loss = pixel_loss_value + args.ssim_weight[i] * ssim_loss_value
            total_loss.backward()
            optimizer.step()  # 更新模型参数

            # # 累加损失
            # all_ssim_loss += ssim_loss_value.item()
            # all_pixel_loss += pixel_loss_value.item()

            # 每隔log_interval记录一次损失信息
            if (batch + 1) % args.log_interval == 0:
                mesg = " SSIM_weight {}\tEpoch {}:\t[{}/{}]\t pixel_loss: {:.2f}\t ssim_loss: {:.2f}\t total_loss: {:.2f}".format(
                     i, e + 1, count, batches, pixel_loss_value, (args.ssim_weight[i] * ssim_loss_value), total_loss
                )
                tbar.set_description(mesg)  # 更新进度条描述
                logging.info(mesg)  # 记录损失信息到日志
                Loss_pixel.append(pixel_loss_value)  # 记录像素损失
                Loss_ssim.append(args.ssim_weight[i] * ssim_loss_value)  # 记录SSIM损失
                Loss_all.append(total_loss)  # 记录总损失
                count_loss += 1
                # all_ssim_loss = 0.
                # all_pixel_loss = 0.

            # # 每隔200 * log_interval保存模型
            # if (batch + 1) % (200 * args.log_interval) == 0:
            #     mef_model.eval()  # 设置模型为评估模式
            #     mef_model.cpu()  # 将模型移动到CPU
            #     # 定义保存模型的文件名和路径
            #     save_model_filename = args.ssim_path[i] + '/' + "Epoch_" + str(e) + "_iters_" + str(count) + "_" + \
            #                           str(time.ctime()).replace(' ', '_').replace(':', '_') + "_" + args.ssim_path[i] + ".model"
            #     save_model_path = os.path.join(args.save_model_dir_autoencoder, save_model_filename)

            #     check_and_create_dir(os.path.dirname(save_model_path))  # 确保保存模型的目录存在
            #     torch.save(mef_model.state_dict(), save_model_path)  # 保存模型参数


            #     mef_model.train()  # 重新设置模型为训练模式
            #     mef_model.cuda()  # 将模型移动到GPU
            #     tbar.set_description("\nCheckpoint, trained model saved at", save_model_path)
            #     logging.info("Checkpoint, trained model saved at {}".format(save_model_path))


    mef_model.eval()
    mef_model.cpu()
    save_model_filename = args.ssim_path[i] + '/' + "Final_epoch_" + str(args.epochs) + "_" + \
                          str(time.ctime()).replace(' ', '_').replace(':', '_') + "_" + args.ssim_path[i] + ".model"
    save_model_path = os.path.join(args.save_model_dir_autoencoder, save_model_filename)
    check_and_create_dir(os.path.dirname(save_model_path))
    torch.save(mef_model.state_dict(), save_model_path)  # 保存最终模型
    logging.info("Done, trained model saved at {}".format(save_model_path))


def check_paths(args):
	try:
		if not os.path.exists(args.vgg_model_dir):
			os.makedirs(args.vgg_model_dir)
		if not os.path.exists(args.save_model_dir):
			os.makedirs(args.save_model_dir)
	except OSError as e:
		print(e)
		sys.exit(1)

if __name__ == "__main__":
    main() 



