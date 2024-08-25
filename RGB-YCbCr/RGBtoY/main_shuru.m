
clc;  % 清空命令窗口
clear all;  % 清除工作区中的所有变量

% 读取指定路径下的图像文件
I_ir = imread(strcat('C:\Users\傅庆戊\Desktop\医学图像训练集\test_image\SPECTpng\', num2str(num), '.png'));
L = length(filepath1);
% 循环遍历图像编号，
for num=1:L
    
    % 将读取的 RGB 图像转换为 YCbCr 颜色空间
    [Y, Cb, Cr] = RGB2YCbCr(I_ir);
    
    % 将 Y 通道图像保存到指定路径，
    imwrite(Y, strcat('C:\Users\傅庆戊\Desktop\医学图像训练集\test_image\SPECTpng_Y\', num2str(num), '.png'));
    
end
