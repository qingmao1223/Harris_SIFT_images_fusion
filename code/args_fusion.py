
class args():
	# training args
	epochs = 10  
	batch_size =8  
	dataset_ir = "/qingmao/fusion/dataset/train_image/SPECTpng_Y"
	dataset_vi = "/qingmao/fusion/dataset/train_image/MRIpng"
	# dataset = "./test_imgs/over_Y"
	# dataset_vi = "./test_imgs/under"
	HEIGHT = 256
	WIDTH = 256

	save_model_dir_autoencoder = "models/MSCA/"
	save_loss_dir = './models/MSCA/loss/'

	cuda = 1
	ssim_weight = [1,10,100,1000,10000]
	ssim_path = ['1e0', '1e1', '1e2', '1e3', '1e4']

	lr = 1e-4  #"learning rate, default is 0.001"
	lr_light = 1e-4  # "learning rate, default is 0.001"
	log_interval = 5
	resume = None
	model_default ='./models/MSCA-2/1e2/Final_epoch_10_Fri_Aug_23_17_15_57_2024_1e2.model'
	output_dir = './models/MSCA/'

	



