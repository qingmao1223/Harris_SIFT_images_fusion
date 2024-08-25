

clear all  % 清除所有变量
clc        % 清除命令行窗口

% 设置要读取的图片格式为.png
Format = '*.png';

% 指定三个文件夹路径
folder1 = 'C:\Users\傅庆戊\Desktop\医学图像训练集\test_image\MRIpng';   % MRI图片的文件夹路径
folder2 = 'C:\Users\傅庆戊\Desktop\医学图像训练集\test_image\SPECTpng';  % 欠曝光图片的文件夹路径
folderf = 'C:\Users\傅庆戊\Desktop\医学图像训练集\test_image\fusion_Y';   % 结果图片的文件夹路径

% 获取指定文件夹下所有.png格式的文件信息
filepath1 = dir(fullfile(folder1, Format));  % MRI图片的文件路径信息
filepath2 = dir(fullfile(folder2, Format));  % 欠曝光图片的文件路径信息
filepathf = dir(fullfile(folderf, Format));  % 结果图片的文件路径信息

% 获取文件数量（以MRI图片的数量为基准）
L = length(filepath1);
cbf = []; crf = [];

% 创建保存结果图片的文件夹路径
rgbFolder = fullfile(folderf, 'rgb');
if ~exist(rgbFolder, 'dir')  % 如果文件夹不存在，则创建它
    mkdir(rgbFolder);
end


% 循环处理100张图片
for pic = 1:L
    % 读取MRI图片和欠曝光图片，以及融合后的亮度图
    img1 = imread(strcat(folder1, '\', num2str(pic), '.png'));  % 读取MRI图片
    img2 = imread(strcat(folder2, '\', num2str(pic), '.png'));  % 读取欠曝光图片
    imgf_y = double(imread(strcat(folderf, '\', num2str(pic), '.png')));  % 读取融合后的亮度通道
    
    % 获取MRI图片的尺寸和通道数
    [height, width, channel] = size(img1);
    if channel == 3  % 如果图片有三个通道（即RGB图片）
        ycbcr1 = double(rgb2ycbcr(img1));  % 将RGB转换为YCbCr颜色空间
        cb1 = ycbcr1(:,:,2);  % 提取Cb通道
        cr1 = ycbcr1(:,:,3);  % 提取Cr通道
    end
    
    % 获取欠曝光图片的尺寸和通道数
    [height, width, channel] = size(img2);
    if channel == 3  % 如果图片有三个通道（即RGB图片）
        ycbcr2 = double(rgb2ycbcr(img2));  % 将RGB转换为YCbCr颜色空间
        cb2 = ycbcr2(:,:,2);  % 提取Cb通道
        cr2 = ycbcr2(:,:,3);  % 提取Cr通道
    end
    
    % 融合Cb/Cr通道
    if exist('cb1', 'var') && exist('cb2', 'var')
        % 如果MRI和欠曝光图片都存在Cb通道
        for i = 1:height
            for j = 1:width
                x1 = cb1(i, j); x2 = cb2(i, j);
                if (x1 == 128) && (x2 == 128)
                    cbf(i, j) = 128;  % 如果两个Cb值都为128，则融合后的Cb也为128
                else
                    % 计算融合后的Cb值
                    cbf(i, j) = (x1 * abs(x1 - 128) + x2 * abs(x2 - 128)) / (abs(x1 - 128) + abs(x2 - 128));
                end
            end
        end
    elseif exist('cb1', 'var')
        cbf = cb1;  % 如果只有MRI图片有Cb通道，直接使用它的Cb通道
    elseif exist('cb2', 'var')
        cbf = cb2;  % 如果只有欠曝光图片有Cb通道，直接使用它的Cb通道
    end
    
    if exist('cr1', 'var') && exist('cr2', 'var')
        % 如果MRI和欠曝光图片都存在Cr通道
        for i = 1:height
            for j = 1:width
                x1 = cr1(i, j); x2 = cr2(i, j);
                if (x1 == 128) && (x2 == 128)
                    crf(i, j) = 128;  % 如果两个Cr值都为128，则融合后的Cr也为128
                else
                    % 计算融合后的Cr值
                    crf(i, j) = (x1 * abs(x1 - 128) + x2 * abs(x2 - 128)) / (abs(x1 - 128) + abs(x2 - 128));
                end
            end
        end
    elseif exist('cr1', 'var')
        crf = cr1;  % 如果只有MRI图片有Cr通道，直接使用它的Cr通道
    elseif exist('cr2', 'var')
        crf = cr2;  % 如果只有欠曝光图片有Cr通道，直接使用它的Cr通道
    end
    
    if exist('cbf', 'var') && exist('crf', 'var')
        % 如果融合后的Cb和Cr通道都存在
        imgf_ycbcr(:,:,1) = imgf_y;  % 使用融合后的亮度通道
        imgf_ycbcr(:,:,2) = cbf;     % 使用融合后的Cb通道
        imgf_ycbcr(:,:,3) = crf;     % 使用融合后的Cr通道
        imgf = uint8(YCbCr2rgb(imgf_ycbcr));  % 将YCbCr转换回RGB
    end

    % 显示原始MRI图片、SPECT图片以及融合后的图片
    figure(1)
    subplot(131), imshow(img1); 
    subplot(132), imshow(img2);
    subplot(133), imshow(imgf);
    
    % 保存融合后的RGB图片
    savepath = fullfile(rgbFolder, [num2str(pic), '.png']);
    imwrite(imgf, savepath);
    
    % 清除变量，防止下一轮循环中的变量冲突
    %clear imgf_ycbcr cb1 cb2 cf1 cf2 cbf crf
    clear imgf_ycbcr cb1 cb2 cr1 cr2 cbf crf

end
