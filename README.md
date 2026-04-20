# PaddleSeg环境搭建,训练,转换rknn指南

**PaddleSeg环境参考版本：**

```bash
Ubuntu22.04
Python3.9
CUDA11.7
cuDnn8.9.7.29
Miniconda3
PaddleSeg-2.8
paddlepaddle_gpu-2.5.2.post117-cp39-cp39-linux_x86_64.whl
paddleseg==2.8.0
paddle2onnx==1.0.0
```

**rknn环境参考版本：**

```bash
Ubuntu22.04
Miniconda3
Python3.8
rknn-toolkit2==2.3.2
```

## 一、PaddleSeg

### 1.环境搭建

```bash
# 使用conda创建虚拟环境
conda create -n ppseg python=3.9
conda activate ppseg

# 根据个人环境安装，下面安装PaddlePaddle命令仅仅是参考（因为我的环境是CUDA11.7,cuDnn8.9.7.29）
python -m pip install paddlepaddle-gpu==2.5.2.post117 -f https://www.paddlepaddle.org.cn/whl/linux/mkl/avx/stable.html

# 准备PaddleSeg,我是PaddleSeg-release-2.8
git clone -b release/2.8.0 https://github.com/PaddlePaddle/PaddleSeg.git
cd PaddleSeg

pip install -r requirements.txt
pip install paddleseg==2.8.0
pip install paddle2onnx==1.0.0
```

### 2.环境测试

测试使用PP-LiteSeg-T模型，基于 Cityscapes数据集，使用了19个类别标注。 Cityscapes数据集有5000张在城市环境中驾驶场景的图像（2975train，500 val，1525 test） ，有30个像素类别标注，图像分辨率为2048*1024。

```bash
# 获取权重文件
wget https://paddleseg.bj.bcebos.com/dygraph/cityscapes/pp_liteseg_stdc1_cityscapes_1024x512_scale0.5_160k/model.pdparams

# 获取测试图片
wget https://paddleseg.bj.bcebos.com/dygraph/demo/cityscapes_demo.png

# 推理预测, --model_path指定模型权重路径，--image_path指定待预测的图片路径，--save_dir指定预测结果保存路径
python tools/predict.py --config configs/pp_liteseg/pp_liteseg_stdc1_cityscapes_1024x512_scale0.5_160k.yml --model_path ./model.pdparams --image_path ../cityscapes_demo.png --save_dir ./output/result
在output/result目录下中查看added_prediction测试结果如下图
```

![p1](./images/p1.png)

### 3.模型训练

#### 3.1数据集导入

在labelme中标注好的图像，标签如下图

![p2](./images/p2.png)

```bash
#在PaddleSeg-release-2.8目录下新建文件夹
mkdir datasets 
将标注好图像，标签的文件夹放入该目录，如下图
```

![p3](./images/p3.png)

#### 3.2数据集格式转换，切分

```bash
#在PaddleSeg-release-2.8目录下,python tools/data/labelme2seg.py后面的两个参数是输入目录，输出目录
python tools/data/labelme2seg.py ./datasets/smartcar1 ./smartcar_ppseg100
#转换完后，结果如下图
```

![p4](./images/p4.png)

对于所有原始图像和标注图像，需要按照比例划分为训练集、验证集、测试集。

PaddleSeg提供了切分数据并生成文件列表的脚本。

```bash
python tools/data/split_dataset_list.py <dataset_root> <images_dir_name> <labels_dir_name> ${FLAGS}
```

参数说明：

- dataset_root: 数据集根目录
- images_dir_name: 原始图像目录名
- labels_dir_name: 标注图像目录名

FLAGS说明：

| FLAG        | 含义                                                         | 默认值             | 参数数目 |
| ----------- | ------------------------------------------------------------ | ------------------ | -------- |
| --split     | 训练集、验证集和测试集的切分比例                             | 0.7 0.3 0          | 3        |
| --separator | txt文件列表分隔符                                            | " "                | 1        |
| --format    | 原始图像和标注图像的图片后缀                                 | "jpg" "png"        | 2        |
| --postfix   | 按文件主名（无扩展名）是否包含指定后缀对图片和标签集进行筛选 | "" ""（2个空字符） | 2        |

使用示例：

```
python tools/data/split_dataset_list.py ./datasets/smartcar_ppseg100 images labels --split 0.6 0.2 0.2 --format png png
```

运行后将在数据集根目录下生成`train.txt`、`val.txt`和`test.txt`，如下图

![p5](./images/p5.png)

#### 3.3准备配置文件

PaddleSeg的配置文件按照模块化进行定义，包括超参、训练数据集、验证数据集、优化器、损失函数、模型等模块信息。

不同模块信息都对应PaddleSeg中定义的模块类，所以PaddleSeg基于配置文件构建对应的模块，进行模型训练、评估和导出。

PaddleSeg中所有语义分割模型都针对公开数据集，提供了对应的配置文件，保存在`PaddleSeg-release-2.8/configs`目录下。

下面是`PaddleSeg-release-2.8/configs/quick_start/pp_liteseg_optic_disc_512x512_1k.yml`配置文件。我们以这个配置文件为例进行详细解读，让大家熟悉修改配置文件的方法。

超参主要包括batch_size和iters，前者是单卡的batch_size，后者表示训练迭代的轮数（单个batch进行一次前向和反向表示一轮）。

每个模块信息中，`type`字段对应到PaddleSeg代码中的模块类名(python class name)，其他字段对应模块类`__init__`函数的初始化参数。所以大家需要参考PaddleSeg代码中的模块类来修改模块信息。

数据集dataset模块，支持的dataset类在`PaddleSeg-release-2.8/paddleseg/datasets`目录下，使用`@manager.DATASETS.add_component`进行注册。

数据预处理方式transforms模块，支持的transform类在`PaddleSeg-release-2.8/paddleseg/transforms/transforms.py`文件中，使用`@manager.TRANSFORMS.add_component`进行注册。

优化器optimizer模块，支持的optimizer类在`PaddleSeg-release-2.8/paddleseg/optimizers`目录下，使用`@manager.OPTIMIZERS.add_component`进行注册。

学习率衰减lr_scheduler模块，支持Paddle提供的所有lr_scheduler类，具体参考[文档](https://www.paddlepaddle.org.cn/documentation/docs/zh/api/paddle/optimizer/Overview_cn.html#about-lr)。

损失函数Loss模块，在`types`字段下分别定义使用的损失函数类，`coef`字段定义每个损失函数的权重。`types`字段下损失函数个数，应该等于`coef`字段数组的长度。如果所有损失函数相同，可以只定义一个损失函数。支持的损失函数类在`PaddleSeg-release-2.8/paddleseg/models/losses/`目录下，使用`@manager.LOSSES.add_component注册`。

模型Model模块，支持的model类在`PaddleSeg-release-2.8/paddleseg/models/`目录下，使用`@manager.MODELS.add_component`注册。

模型Model模块，支持的backbone类在`PaddleSeg-release-2.8/paddleseg/models/backbones`目录下，使用`@manager.BACKBONES.add_component`注册。

**smartcar配置文件示例：**

```yaml
_base_: 'configs/_base_/cityscapes.yml'

batch_size: 16
iters: 5000

optimizer:
  weight_decay: 5.0e-4

lr_scheduler:
  warmup_iters: 1000
  warmup_start_lr: 1.0e-5
  learning_rate: 0.005

loss:
  types:
    - type: CrossEntropyLoss
    - type: CrossEntropyLoss
    - type: CrossEntropyLoss
  coef: [1, 1, 1]

train_dataset:
  type: Dataset
  dataset_root: datasets/smartcar_ppseg100
  train_path: datasets/smartcar_ppseg100/train.txt
  num_classes: 2
  transforms:
    - type: ResizeStepScaling
      min_scale_factor: 0.5
      max_scale_factor: 1.5
      scale_step_size: 0.25
    - type: RandomPaddingCrop
      crop_size: [512, 512]
    - type: RandomHorizontalFlip
    - type: Normalize
  mode: train

val_dataset:
  type: Dataset
  dataset_root: datasets/smartcar_ppseg100
  val_path: datasets/smartcar_ppseg100/val.txt
  num_classes: 2
  transforms:
    - type: Normalize
  mode: val

model:
  type: PPLiteSeg
  backbone:
    type: STDC1
    pretrained: https://bj.bcebos.com/paddleseg/dygraph/PP_STDCNet1.tar.gz
  num_classes: 2
  arm_out_chs: [32, 64, 128]
  seg_head_inter_chs: [32, 64, 64]

test_config:
  aug_eval: False
```

#### 3.4模型训练

安装好CUDA，cuDNN环境，准备好配置文件后，我们使用`tools/train.py`脚本进行模型训练。

```bash
export CUDA_VISIBLE_DEVICES=0 # Linux上设置1张可用的卡

python tools/train.py --config ./smartcar.yml --do_eval --use_vdl --save_interval 500 --save_dir  ./trained_output
```

上述训练命令解释：

- `--config`指定配置文件。
- `--save_interval`指定每训练特定轮数后，就进行一次模型保存或者评估（如果开启模型评估）。
- `--do_eval`开启模型评估。具体而言，在训练save_interval指定的轮数后，会进行模型评估。
- `--use_vdl`开启写入VisualDL日志信息，用于VisualDL可视化训练过程。
- `--save_dir`指定模型和visualdl日志文件的保存根路径。

**注：这里开始训练后，可能会报错，我遇到了：**

```bash
ValueError: (InvalidArgument) The axis is expected to be in range of [0, 0), but got 0 [Hint: Expected axis >= -rank && axis < rank == true, but received axis >= -rank && axis < rank:0 != true:1.] (at ../paddle/phi/infermeta/multiary.cc:961)
```

解决方法：

```bash
#在以下目录中，更改metrics.py文件
/home/luo/miniconda3/envs/ppseg/lib/python3.9/site-packages/paddleseg/utils/metrics.py

#将这部分
pred_area = paddle.concat(pred_area)
label_area = paddle.concat(label_area)
intersect_area = paddle.concat(intersect_area)

#修改为
pred_area = paddle.stack(pred_area)
label_area = paddle.stack(label_area)
intersect_area = paddle.stack(intersect_area)
```

如下图，改正后为红框所示：

![p6](./images/p6.png)

还可能出现warning，这个可以不用管，正常训练就行

![p7](./images/p7.png)

训练完成后如下图

![p9](./images/p9.png)

### 4.onnx模型导出

#### 4.1使用PaddleSeg工程文件tools/export.py导出模型

导出paddle静态图模型，为了能在开发板上部署input_shape设置为1x3x512x512，设置output_op为none

```bash
python tools/export.py --config smartcar.yml --input_shape 1 3 512 512 --output_op none --model_path ./trained_output/best_model/model.pdparams  --save_dir ./onnx_output
```

使用命令导出模型后，在./onnx_output目录下查看导出模型：

![p8](./images/p8.png)

#### 4.2使用Paddle2onnx工具，将paddle模型转换成onnx模型

```bash
# 切换到onnx_output目录
cd onnx_output

# 使用paddle2onnx工具将paddle静态图模型转换成onnx模型
paddle2onnx --model_dir ./ --model_filename model.pdmodel --params_filename model.pdiparams --opset_version 11 --save_file smartcar.onnx
```

在onnx_output目录下即可得到`smartcar.onnx`

## 二、rknn

### 1.环境搭建

```bash
# 使用conda创建虚拟环境
conda create -n rknn python=3.8
conda activate rknn
#安装rknn_toolkit2
pip install rknn_toolkit2-2.3.2-cp38-cp38-manylinux_2_17_x86_64.manylinux2014_x86_64.whl
pip install -r requirements_cp38-2.3.2.txt
```

下载链接：[rknn-toolkit2/rknn-toolkit2/packages/x86_64 at master · airockchip/rknn-toolkit2](https://github.com/airockchip/rknn-toolkit2/tree/master/rknn-toolkit2/packages/x86_64)

### 2.`ppseg_convert_rknn`的使用

#### 2.1无需量化模型(float16)

##### 2.1.1打开`convert.py`按下图设置

![p10](./images/p10.png)

参数解释：

- `ONNX_MODEL`指定需要转换的onnx模型。
- `RKNN_MODEL`指定导出的rknn模型名。
- `QUANTIZE_ON`量化选项开关，True为开启量化，False为关闭量化。
- `DATASET`量化数据集路径。
- `IMA_PATH`测试图片路径。

```bash
#运行转换脚本，并测试
python convert.py 
```

转化成功后如下图所示

![p11](./images/p11.png)

在`ppseg_convert_rknn`目录下会得到测试生成的蒙版`result.jpg`，叠加了蒙版的原图`overlat.jpg`，`smartcar100-float.rknn`

![result](./images/result.jpg)

![overlay](./images/overlay.jpg)

**至此模型转换成功**

#### 2.2量化模型(int8)

##### 2.2.1生成量化数据集(这一步很重要，关系到量化精度)

量化数据集根据你的训练数据集的数量选择，一般是1/3

将训练数据集总数的1/3图片，放入`ppseg_convert_rknn`目录下的`img`文件夹中

```bash
#运行量化数据集生成脚本
python gen_dataset.py 
```

然后会在`ppseg_convert_rknn`下生成`dataset_raw`和`dataset.txt`如下图

![p13](./images/p13.png)

##### 2.2.2打开`convert.py`按下图设置

![p12](./images/p12.png)

参数解释：

- `ONNX_MODEL`指定需要转换的onnx模型。
- `RKNN_MODEL`指定导出的rknn模型名。
- `QUANTIZE_ON`量化选项开关，True为开启量化，False为关闭量化。
- `DATASET`量化数据集路径。
- `IMA_PATH`测试图片路径。

```bash
#运行转换脚本，并测试
python convert.py 
```

转换成功后，如下图

![p14](./images/p14.png)

![p15](./images/p15.png)

在`ppseg_convert_rknn`目录下会得到测试生成的蒙版`result.jpg`，叠加了蒙版的原图`overlat.jpg`，`smartcar100-int.rknn`

![result](./images/result-int.jpg)

![overlay](./images/overlay-int.jpg)

**注：这里效果不太好因为我只训练了100张图，量化数据集放了5张**

**至此量化模型转换成功**

## 三、板端效果展示(float16模型为例)

帧率如图

![p16](./images/p16.png)

视频如下

![road](./images/road.gif)





