import os, torch
import torchvision.models as models
from Code.model import resnet_feature_extractor

# Setup work
device_ids = [torch.device("mps")]
data_path = 'data/'
model_save_dir = 'models/'
model_name = 'compnet'

dataset = 'coco' # pascal3d+
nn_type = 'vgg' #vgg, resnet50, resnext, resnet152
vMF_kappa=30
vc_num = 512

categories = ['aeroplane', 'bicycle', 'boat', 'bottle', 'bus', 'car', 'chair', 'diningtable', 'motorbike', 'sofa',
			  'train', 'tvmonitor']
cat_test = ['aeroplane', 'bicycle', 'bus', 'car', 'motorbike', 'train']

if nn_type =='vgg':
	layer = 'pool5'  # 'pool5','pool4'
	if layer == 'pool4':
		extractor=models.vgg16(pretrained=True).features[0:24]
	elif layer =='pool5':
		extractor = models.vgg16(pretrained=True).features
elif nn_type[:6]=='resnet' or nn_type=='resnext' or nn_type=='alexnet':
	layer = 'last' # 'last','second'
	extractor=resnet_feature_extractor(nn_type,layer)

extractor.to(device_ids[0]).eval()

init_path = model_save_dir+'init/'.format(nn_type)
if not os.path.exists(init_path):
	os.makedirs(init_path)

dict_dir = init_path+'dictionary_{}_{}_{}_{}_{}_{}/'.format(model_name,dataset,nn_type,layer,vc_num,vMF_kappa)
if not os.path.exists(dict_dir):
	os.makedirs(dict_dir)

sim_dir = init_path+'similarity_{}_{}_{}_{}_{}_{}/'.format(model_name,dataset,nn_type,layer,vc_num,vMF_kappa)

Astride_set = [2, 4, 8, 16, 32]  # stride size
featDim_set = [64, 128, 256, 512, 512]  # feature dimension
Arf_set = [6, 16, 44, 100, 212]  # receptive field size
Apad_set = [2, 6, 18, 42, 90]  # padding size

if layer =='pool4' or layer =='second':
	Astride = Astride_set[3]
	Arf = Arf_set[3]
	Apad = Apad_set[3]
	offset = 3
elif layer =='pool5' or layer == 'last':
	Astride = Astride_set[3]
	Arf = 170
	Apad = Apad_set[4]
	offset = 3
