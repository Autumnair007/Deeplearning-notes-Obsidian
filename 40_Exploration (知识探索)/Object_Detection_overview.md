---
type: overview-note
tags: [cv, object-detection]
status: todo
---
# 目标检测完整流程

> 给一张图，检测器返回数量可变的记录，每条包含一个实例的类别、边界框和分数。模型从图像特征构造候选预测，训练时把候选与标注配对，推理时把网络输出整理成检测结果。再用带标注的图像检查它找到了多少目标、误报了多少，以及框是否贴近目标。边界框的交并比会在这几个环节反复出现，比较的对象随环节改变。

## 1. 一张图里有谁，各自在哪里

假设仓库摄像头的一张图里有两个纸箱。图像分类可以告诉我们图中有纸箱。目标检测要分别返回两个纸箱的框，每条记录可以写成 `(类别, 分数, 坐标)`。若画面里没有任务所定义的目标，最终结果可以为空。本文讨论固定类别表下的二维水平框检测，框边与图像坐标轴平行。训练时提供图片和每个实例的类别、框，推理时提供待检测的图片。

![海滩照片中的行人、风筝和冲浪板预测框](../99_Assets%20%28资源文件%29/images/Object_Detection/01_detection_example.png)

*TensorFlow Hub 教程在一张真实海滩照片上运行 CenterNet 得到的结果。绿色框是行人，橙色框是风筝，粉色框是冲浪板，框上的文字给出类别和模型分数。画面里多个同类实例分别有框，两名近处行人框内还绘有模型预测的关键点。教程的显示分数阈值为 0.30。图片保留教程原样，距离较近的框标签有重叠。* [TensorFlow Hub 教程](https://www.tensorflow.org/hub/tutorials/tf2_object_detection#visualizing_the_results) · [教程原图](https://www.tensorflow.org/static/hub/tutorials/tf2_object_detection_files/output_2O7rV8g9s8Bz_0.png)

教程页面内容使用 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。底图为 Michael Miley 拍摄的 [Kites and Cold](https://www.flickr.com/photos/mike_miley/4678754542/)，采用 [CC BY-SA 2.0](https://creativecommons.org/licenses/by-sa/2.0/)。

| 想回答的问题 | 对应任务和输出 |
|---|---|
| 图里有没有纸箱？ | 图像分类为整张图输出类别 |
| 两个纸箱分别在哪里？ | 目标检测为每个纸箱输出一个框 |
| 哪些像素是纸箱？ | 语义分割给像素分类，同类像素共享标签 |
| 哪些像素属于第一个纸箱，哪些属于第二个？ | 实例分割为每个纸箱输出一个像素掩码 |
| 下一帧里的哪个框是先前那个纸箱？ | 多目标跟踪给跨帧匹配的实例分配持续 ID |

水平框会圈入背景和遮挡物，适合向下游提供粗位置。第 7 节接着讲检测论文怎样改变候选和监督，第 8 节用同一个场景比较框与掩码。

## 2. 框的坐标和交并比

### 同一个框有几种写法

采用图像左上角为原点、向右为 $x$ 正方向、向下为 $y$ 正方向的连续边界坐标。设图像宽 $W=1000$、高 $H=800$，一个纸箱的框 $A$ 从 $(100,120)$ 到 $(400,520)$，宽 $400-100=300$，高 $520-120=400$，中心是两对边界坐标的中点 $(250,320)$。这个约定下，合法框满足 $0\le x_1<x_2\le W$、$0\le y_1<y_2\le H$。

| 表示 | 四个量的含义 | 框 $A$ 的写法 |
|---|---|---|
| `xyxy` | 两个对角点 $x_1,y_1,x_2,y_2$ | `(100, 120, 400, 520)` |
| COCO `bbox` | 左上角和宽高 $x_1,y_1,w,h$ | `[100, 120, 300, 400]` |
| `cxcywh` | 中心和宽高 $c_x,c_y,w,h$ | `(250, 320, 300, 400)` |
| Ultralytics YOLO 标注中的框 | $c_x,w$ 除以 $W$，$c_y,h$ 除以 $H$ | `0.25 0.40 0.30 0.50` |

若类别 ID 为 0，YOLO 一行标注就是 `0 0.25 0.40 0.30 0.50`。COCO 用 `image_id` 把标注关联到图片，`category_id` 表示数据集的类别 ID。跨格式转换还要核对类别映射、坐标原点和像素边界约定。Pascal VOC 一类的旧数据和读取器可能用整数像素闭区间，此时宽高的计算规则取决于对应的格式实现。用几张图把转换后的框画回原图，能直接发现宽高互换、中心误当左上角等问题。

格式定义可回查 [COCO API 的 `loadRes`](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/coco.py#L329) 和 [Ultralytics 检测数据格式](https://docs.ultralytics.com/datasets/detect/)。

### IoU 衡量两块区域重叠了多少

IoU（Intersection over Union，交并比）把重叠的面积除以两者覆盖的总面积。设框 $B=(160,120,460,520)$，它比 $A$ 向右偏了 60 像素。交集的左边界取较靠右的一条，右边界取较靠左的一条，所以交集宽 $400-160=240$，上下边界相同，交集高仍为 400。

$$
\operatorname{IoU}(A,B)
= \frac{|A\cap B|}{|A\cup B|}
= \frac{96\,000}{120\,000 + 120\,000 - 96\,000}
= \frac{2}{3}.
$$

这里 $|\cdot|$ 表示区域面积，面积相加时交集算了两遍，所以并集要减掉一次交集。两个有效框完全重合时 IoU 为 1，无面积重叠时为 0。对同样大小、只做水平偏移的两个框，偏移相同的像素数时，较窄的框通常损失更大比例的重叠，这也是小框容易受像素偏差影响的一个原因。在分割中也能对两个像素集合算 IoU，集合元素从矩形覆盖的区域换成了掩码像素。参见仓库中的 [Dice 系数和 IoU](../20_Areas%20%28应用领域%29/CV%20%28计算机视觉%29/1_CV_Theory%20%28理论%29/Concept_Notes/Dice系数和IoU.md)。

![两个水平框的交集和并集](../99_Assets%20%28资源文件%29/images/Object_Detection/02_boxes_iou.png)

*图中 $A$ 与 $B$ 的重叠部分宽 240、高 400。把各框覆盖的区域合起来得到并集，重叠区域只计一次。教学示意。*

## 3. 从图像特征得到一批候选

### 为什么要看多种分辨率

骨干网络（Backbone）把图像变成若干**特征图**。特征图仍然保留二维网格，每个位置存着一组学到的数值，用来描述它所看到的区域。网格分辨率通常比输入低。若模型输入为 $640\times640$，步幅（stride）8 的一层可以是 $80\times80$，步幅 32 的一层可以是 $20\times20$。步幅表示相邻特征位置在输入上大约相隔多少像素。若远处纸箱在输入图中只有 12 像素宽，前者从更密的空间位置提取特征，通常更有利于保留位置细节。每个位置还能从周围较大范围汇集信息，感受到的范围与步幅是两个量。

Feature Pyramid Network（FPN，特征金字塔网络）是一种常见的多尺度融合。它把较深、较粗的特征图上采样到更细的网格，再用横向连接与骨干中同分辨率的特征融合，让细网格同时利用浅层的空间细节和深层的语义信息。融合模块常称为 Neck，输出供检测头（Head）使用。检测头负责把特征转成类别分数和框的位置预测。独立的目标性分数（objectness）只出现在部分模型中，表示候选处有物体的程度，具体如何组合类别分数取决于该模型的定义。

FPN 的原论文图 3 画出了骨干特征的横向连接，以及粗层特征逐级上采样的方向。[FPN 原论文](https://openaccess.thecvf.com/content_cvpr_2017/papers/Lin_Feature_Pyramid_Networks_CVPR_2017_paper.pdf)。

### 模型以什么为单位做预测

所有路线都要产出类别与框，变化主要在于**先形成哪些可用于预测的单位**。锚框是预设位置、尺寸和宽高比的参考矩形，模型可以预测它往哪移动、宽高怎么变。候选区域是从这张具体图像中提出的可能含有目标的框，可以来自对锚框的调整与筛选。

| 路线 | 预测单位从哪里来 | 从单位得到检测的方式 |
|---|---|---|
| 两阶段 Faster R-CNN | 区域提议网络（RPN）在共享特征图上预测前景分数与框偏移，筛出一批候选区域 | 在每个感兴趣区域（RoI）从共享特征图取固定大小的区域特征，再分类和精修框。原版使用 RoI Pooling |
| 单阶段密集检测，SSD、经典 RetinaNet 和部分 YOLO 版本 | 在多尺度特征图上的位置布置锚框，或使用模型定义的其他预测单位 | 检测头直接输出类别与位置，不经过单独的区域分类阶段。YOLO 各版本的预测单位和后处理有所不同 |
| 单阶段无锚框，FCOS | 从特征图上的位置出发，无需为每个位置预设多种宽高的矩形框 | 预测这个位置到框四条边的距离。例如从框内点 $(220,300)$ 到框 $A$ 的左、上、右、下边依次为 $(120,180,180,220)$ |
| 原始 DETR 的集合预测 | 一组可学习的目标查询（object queries）从图像特征中读取信息 | 每个查询输出一个框和分类，包括“无目标”类别。查询是输出槽位，无需预先把某个查询指定给“左边纸箱”或某一类别 |

“一阶段、两阶段”关心有没有单独的提议和区域分类步骤，“锚框、位置、查询”描述预测单位。Faster R-CNN 的 RPN 也用锚框，FCOS 虽然无锚框，训练时仍然要确定哪些位置负责哪些目标。部署速度还受到输入尺寸、骨干规模、候选数量和运行设备的影响。

可对照各方法的原始机制看候选如何形成。[Faster R-CNN](https://arxiv.org/pdf/1506.01497) · [SSD](https://arxiv.org/pdf/1512.02325) · [原版 YOLO](https://openaccess.thecvf.com/content_cvpr_2016/papers/Redmon_You_Only_Look_CVPR_2016_paper.pdf) · [FCOS](https://openaccess.thecvf.com/content_ICCV_2019/papers/Tian_FCOS_Fully_Convolutional_One-Stage_Object_Detection_ICCV_2019_paper.pdf) · [原版 DETR](https://arxiv.org/pdf/2005.12872)。

## 4. 训练时怎样告诉模型哪个候选该学什么

### 先分配监督，再计算损失

假设一张图只标了两个纸箱，检测头却产生几千个位置的预测。要计算分类和定位误差，得先知道哪些单位应该学习框 $A$、哪些应该学习另一个纸箱、哪些只学习背景。这个环节叫目标分配（target assignment），输入是标注和模型定义的锚框、位置或当前预测，输出是配对或每个单位的监督目标。被忽略的单位不会贡献相应训练损失。

- **锚框或位置的分配。** 一些锚框方法用参考框与标注框的 IoU 来确定正负样本。例如某个参考框几何上等于 $B$，它与标注框 $A$ 的 IoU 为 $2/3$，采用“至少 0.6 为正”这一教学规则时就可以获得定位监督。实际阈值、是否强制分配最匹配锚框等都以模型实现为准。像 FCOS 这样的点式方法也可以用点是否在框内、所在特征层的尺度范围等规则做分配。一个真实框可以监督多个单位，推理时因此可能收到几条针对同一物体的预测。
- **DETR 的分配。** 每张图把预测槽位与真实目标组成两组，用分类与框位置相关的代价找总体代价最小的一一配对。用来求这个配对的算法称为匈牙利算法。假设有 100 个查询且图中有两个真实目标，会有两个查询得到目标类别和框的监督，其余查询学习输出“无目标”。这个匹配用在训练阶段，推理时没有标注参与。

检测损失可以抽象成若干项的加权和。一些设计只需分类和定位，另一些还会单独约束目标性或定位质量。

$$
L=\lambda_{\rm cls}L_{\rm cls}+\lambda_{\rm box}L_{\rm box}+\lambda_{\rm obj}L_{\rm obj}.
$$

这里 $L_{\rm cls}$ 衡量类别预测的误差，$L_{\rm box}$ 约束配对成功的框，$L_{\rm obj}$ 适用于有独立目标性监督的设计，各个 $\lambda$ 控制该项的相对权重。框回归（连续坐标预测）可以惩罚坐标偏差，也可以用基于 IoU 的损失约束整体框形。在两个框毫无交集的区域，单纯用 $1-\mathrm{IoU}$ 会在一定范围内保持常数。GIoU 利用两框的最小外接矩形增加分离时的几何信号。分类一侧，密集预测常面对大量容易分对的背景位置，RetinaNet 的 Focal Loss 给这类样本较低权重，让有难度的分类样本在训练中占更大比重。

优化器根据损失的梯度更新模型参数，再用独立验证图检查实际检测表现。常见起点是把已有模型权重迁移到自己的数据，再根据任务训练或微调。训练损失是优化反馈，验证则按检测协议检查模型是否真的找对了目标。留存权重时，最近一次训练状态可用于续训，选出的部署候选权重则应与具体的验证指标、数据版本和推理配置一起记录。

定位及分类损失的原始说明见 [GIoU](https://arxiv.org/pdf/1902.09630) 和 [Focal Loss / RetinaNet](https://openaccess.thecvf.com/content_ICCV_2017/papers/Lin_Focal_Loss_for_ICCV_2017_paper.pdf)。

## 5. 推理时把网络输出变成原图上的框

一条常见路径是**记录预处理变换 → 模型前向 → 解码框及类别分数 → 筛选与去重 → 映射回原图**。解码将相对于锚框的偏移、相对于位置的边界距离或归一化坐标还原为一个实际矩形。分数可以用来排序，只有在额外验证过分数校准时，才可把某个分数视为类似预测正确率的概率。部署还可能限制每图最多返回多少条结果。

### 分数过滤与重叠去重

沿用同一张图。标注 $G_1$ 的几何等于 $A$，另一个纸箱的标注 $G_2$ 的几何等于 $C=(620,150,760,450)$。设模型给出三个同类预测，$A$ 得 0.95，偏移框 $B$ 得 0.80，$C$ 得 0.40。三个预测都超过分数阈值 0.30，可以进入去重。

常见的按类贪心 NMS（Non-Maximum Suppression，非极大值抑制）先保留当前最高分框，再压掉与它的 IoU 超过阈值的同类低分框，接着处理未被压掉的框。若 NMS IoU 阈值是 0.50，$A$ 保留、$B$ 被抑制，因为 $\mathrm{IoU}(A,B)=2/3$，而 $C$ 与 $A$ 不相交，也会保留。两件真实物体挨得很近时，它们的预测也可能高度重叠，同样的规则就可能误删一件。原始 DETR 在训练中用一一配对鼓励每个目标只占一个预测槽位，推理可直接筛选查询结果，无需传统 NMS。

这里用的是 torchvision 一类实现的比较规则，框间 IoU **严格大于**阈值才抑制低分框。[torchvision NMS](https://docs.pytorch.org/vision/stable/generated/torchvision.ops.nms.html) · [按类别执行 NMS](https://docs.pytorch.org/vision/stable/generated/torchvision.ops.batched_nms.html)。

### 原图坐标要从同一个变换反解

等比例缩放加填充（letterbox）时，先以缩放比例 $s$ 处理图像，再记录左、上填充 $p_x,p_y$。原图 $1000\times800$ 进入 $640\times640$ 的输入，取 $s=0.64$，缩放得到 $640\times512$，上下各填 64，左右填充为 0。每一个角点 $(x,y)$ 在输入中落于 $(x',y')=(sx+p_x,sy+p_y)$。框 $A$ 对应 $(64,140.8,256,396.8)$。要画回去，先减去填充，再除以比例。

$$
x=(x'-p_x)/s, \qquad y=(y'-p_y)/s.
$$

直接拉伸时分别记录横向和纵向的不同缩放比例。实际实现可能因取整或对齐产生不对称填充，应使用每张图实际采用的参数，在恢复后按输出约定将框裁到原图边界。

![原图同一个纸箱框经缩放填充后再映射回原图](../99_Assets%20%28资源文件%29/images/Object_Detection/04_letterbox.png)

*蓝色箭头从原图指向模型输入，表示先缩放再填充。绿色箭头表示回到原图，先减去填充，再除以缩放比例。两个坐标系按相同的显示宽度绘制，各自的像素数以图中标注为准。教学示意。*

具体的缩放、填充和回映可以对照 [Ultralytics 的 LetterBox](https://docs.ultralytics.com/reference/data/augment/#ultralytics.data.augment.LetterBox) 与 [`scale_boxes`](https://docs.ultralytics.com/reference/utils/ops/#ultralytics.utils.ops.scale_boxes)。

## 6. 从匹配算出 Precision、Recall 和 AP

### 匹配以后才知道哪条预测算对

以一个类别、一个指定的 IoU 门槛为例。评价器在同一张图里，按分数从高到低处理预测，尝试匹配同类、IoU **达到**门槛且未被占用的普通标注。匹配成功的预测是正确检测（TP，true positive），其余参与评价的预测算误检（FP，false positive），尚未匹配的普通标注是漏检（FN，false negative）。忽略区域和 `iscrowd`（群体标注）在 COCO 中有单独的匹配和计数规则，入门例子只算普通标注。

| 在 IoU 门槛 0.50 下的候选 | 状态 | 累计 Precision | 累计 Recall |
|---|---|---|---|
| 加入 $A$，分数 0.95 | TP，匹配 $G_1$ | $1/1$ | $1/2$ |
| 再加入 $B$，分数 0.80 | FP，$G_1$ 已被 $A$ 匹配 | $1/2$ | $1/2$ |
| 再加入 $C$，分数 0.40 | TP，匹配 $G_2$ | $2/3$ | $2/2$ |

这张表为观察重复框，假设三条预测都交给评价器。若先按前文执行 NMS，第二行的 $B$ 从预测列表中消失，评价器只接收 $A$ 与 $C$。若只剩偏移框 $B$ 可匹配 $G_1$，在 0.50 下它能匹配，在 0.75 下它与 $G_1$ 的 IoU 不足，记一条 FP，同时 $G_1$ 仍是 FN。这样可以把定位偏差和去重造成的差异分开看。

$$
\mathrm{Precision}=\frac{\mathrm{TP}}{\mathrm{TP}+\mathrm{FP}},\qquad
\mathrm{Recall}=\frac{\mathrm{TP}}{\mathrm{TP}+\mathrm{FN}}.
$$

Precision（精确率）问返回的检测里有多少是真的，Recall（召回率）问标注里的目标找到了多少。例如先做 NMS，再把分数阈值从 0.30 提到 0.50，仅剩 $A$，精确率仍为 1，召回率就从 1 降到 $1/2$。这说明了阈值为什么应该结合业务对漏报和误报的代价来选。

### 三种阈值各自比较什么

| 环节 | 比较对象 | 改变阈值时会怎样 |
|---|---|---|
| 推理的分数阈值 | 一条预测的分数 | 改变哪些预测可进入结果 |
| 推理的 NMS IoU 阈值 | 两个预测框 | 改变低分重叠框是否被抑制 |
| 评估的匹配 IoU 阈值 | 预测框与同类标注框 | 改变什么定位质量能计作正确 |

训练中如用锚框 IoU 做分配，比较的又是训练单位和标注框，结果决定损失监督。评估时只使用已得到的预测及其得分。

![训练分配、推理去重与评估匹配](../99_Assets%20%28资源文件%29/images/Object_Detection/03_assignment_inference.png)

*标注进入训练分配和评估匹配。推理的去重比较预测框，评估比较预测与标注。三处的目的分别是提供监督、筛除重复结果和统计检测性能。教学示意。*

### AP 概括一整条排序曲线

给定类别和匹配门槛，评价器先在各图内匹配，再把同一类别的预测汇集起来，按分数从高到低计算累计的 Precision、Recall。AP（Average Precision，平均精度）是由插值规则汇总这条 PR（Precision–Recall）曲线的数值。COCO 参考实现对精确率取从当前召回率向后的最大值，形成精确率包络，再在 0 到 1 的 101 个召回率点上采样平均。对上表中未做 NMS 的三个框，在匹配门槛 0.50 下，召回率 0 到 0.50 的 51 个采样点对应的最高精确率为 1，0.51 到 1 的 50 个采样点为 $2/3$，这个单类 AP 等于 $(51\times1+50\times 2/3)/101\approx0.835$。

固定同一批预测和排序时，AP 由每一项是否匹配成功决定。单调变换分数且保持排名可以不改变 AP，但现场如果继续使用原来的分数阈值，返回结果可能改变。

COCO 的 AP50、AP75 分别固定匹配 IoU 为 0.50、0.75，再跨有效类别平均。常说的 COCO 主 AP（也常写成 `AP50:95` 或 `mAP50–95`）把 0.50 到 0.95、间隔 0.05 的十档门槛也纳入平均，并采用主指标的面积范围及最大检测数设置（`maxDets=100`）。COCO 还报告小、中、大目标的 AP，参考实现使用 $32^2$ 和 $96^2$ 平方像素作面积分界，真实目标用数据集中的 `area` 字段分组。单独写 `mAP` 时，比较前应确认类别、IoU 区间、评估实现和最大检测数。

用 AP 比较排序与定位，用验证集选分数阈值、NMS 阈值等线上工作点，在独立测试集用固定配置报告 Precision、Recall、每张图或每小时的误报数。若对漏检更敏感，可以在验证集先设可接受的误报上限，再查看该工作点能覆盖多少标注。评估 AP 时还要注意任何前置分数过滤是否已把低分预测截去，因为那会改变可达到的召回范围。

匹配顺序、插值采样和面积分组见 [COCO 官方评估实现](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py)。

## 7. 代表性论文怎样改变检测的数据流

前面已经出现了候选区域、特征位置、锚框和查询槽。读这些论文时，可以顺着一张图问三个问题。特征算几次？谁负责预测某个物体？多个预测指向同一个目标时，训练和推理各自怎么处理？2010 年代中期，基于区域提议和直接密集预测的检测器并行发展。FPN 一类特征融合模块可以跨路线复用。

### R-CNN 到 Faster R-CNN 的共享计算与候选生成

**R-CNN**（2014）先用 Selective Search（按颜色、纹理和形状等相似性逐步合并图像区域的算法）提出一批可能含有目标的区域。每个区域都从原图裁出，变形到卷积神经网络（CNN）的固定输入大小，单独运行一次网络提特征，再用按类别训练的线性分类器打分，并可用框回归修正位置。几百个互相重叠的区域可能反复对同一片像素做卷积，特征计算随区域数增长。[R-CNN 原论文](https://openaccess.thecvf.com/content_cvpr_2014/papers/Girshick_Rich_Feature_Hierarchies_2014_CVPR_paper.pdf)。

**Fast R-CNN**（2015）把顺序改成先在整张图上算一遍卷积特征，再把外部算法给出的区域投到共享特征图。RoI Pooling（区域池化）把一个大小任意的区域分成固定数量的小格，每格取最大特征值。这样每个区域都能得到尺寸一致的特征，供分类和框回归共同训练。重复卷积大幅减少，但生成区域的外部步骤仍需单独运行。[Fast R-CNN 原论文](https://openaccess.thecvf.com/content_iccv_2015/papers/Girshick_Fast_R-CNN_ICCV_2015_paper.pdf)。

**Faster R-CNN**（2015）让区域提议网络（RPN）也读同一张特征图。第一阶段给预设锚框预测类无关的前景分数和坐标偏移，解码、筛选后得到当前图的**候选区域**。第二阶段在候选区域提取特征，再判断具体类别、精修边界框。用纸箱作例子，锚框是看图前定义的参考矩形，候选区域从这张图的特征推出来，最终框还经过第二阶段细化。共享特征省去了外部提议流程，同时保留了逐区域识别的计算成本。[Faster R-CNN 原论文](https://arxiv.org/pdf/1506.01497)。

### YOLO、SSD、RetinaNet 和 FCOS 怎样处理尺度和分配

**原版 YOLO（YOLOv1，2016）** 让整张图一次通过网络，直接预测类别与框。物体中心落在哪个网格，那个格子就负责预测它。在原论文的 Pascal VOC 配置里，每格有两个框预测，共享一组类别预测。每格输出固定，同一格里挤着多个小目标时，能表达的实例就受限。预测重叠时也可用 NMS 去重。**YOLOv2**（2017）从训练集的框尺寸聚类得到锚框宽高，用它们作参考预测框的尺寸，中心仍相对所在网格预测。读 YOLO 系列时，可以问清具体版本采用的预测单位、监督和去重方式。[YOLO](https://openaccess.thecvf.com/content_cvpr_2016/papers/Redmon_You_Only_Look_CVPR_2016_paper.pdf) · [YOLOv2](https://openaccess.thecvf.com/content_cvpr_2017/papers/Redmon_YOLO9000_Better_Faster_CVPR_2017_paper.pdf)。

**SSD**（2016）把密集预测分散到不同分辨率的特征图，在各层的每个位置放多个默认框，覆盖不同大小和宽高比，再为它们预测类别和坐标偏移。用同一张图里的近处大纸箱和远处小纸箱来想，模型可以在不同尺度的格子上提供合适的参考框。候选增多也意味着背景预测多，SSD 训练时会挑出损失较高的负样本来控制负样本数量。随后提出的 **FPN**（2017）增加了不同层之间的信息传递，把深层特征上采样后与同尺寸的浅层特征相加，让细网格保留空间细节，同时也能读取深层语义。这个融合设计可接到两阶段或密集检测器上。[SSD](https://arxiv.org/pdf/1512.02325) · [FPN](https://openaccess.thecvf.com/content_cvpr_2017/papers/Lin_Feature_Pyramid_Networks_CVPR_2017_paper.pdf)。

**RetinaNet**（2017）把 FPN 与密集锚框结合，再用 Focal Loss 随模型的预测难度调整分类损失的权重。一个已经被高置信度判为背景的负样本，给训练的影响很小。和 SSD 挑选高损失负样本的做法相比，Focal Loss 给出了连续的权重。两种思路都针对同一个问题，即大量容易的背景位置可能盖过稀少的前景信号。[RetinaNet / Focal Loss 原论文](https://openaccess.thecvf.com/content_ICCV_2017/papers/Lin_Focal_Loss_for_ICCV_2017_paper.pdf)。

**FCOS**（2019）移除了每个位置的预设框形状，用框内特征位置到左、上、右、下边界的四个距离表示框。这样省下锚框尺寸和宽高比的设计，分配规则依旧要决定某一点负责哪一个框，以及哪些特征层负责哪种尺寸。FCOS 还预测中心度（center-ness），让远离所分配目标中心的位置通常得到更低的排序分数，原版推理仍会用 NMS。[FCOS 原论文](https://openaccess.thecvf.com/content_ICCV_2019/papers/Tian_FCOS_Fully_Convolutional_One-Stage_Object_Detection_ICCV_2019_paper.pdf)。

### DETR 到 RT-DETR 的集合预测与计算优化

**原始 DETR**（2020）把检测视为一组输出。固定数量的学习查询在解码器中彼此交换信息，再从编码后的图像特征读取与目标有关的内容。训练按照第 4 节的一一匹配分配监督，两个查询都指向同一个纸箱时，最多一个获得该箱的正样本监督，另外的查询如果未匹配其他目标就学习“无目标”。因此原版推理可以直接选出有效槽位，无需传统 NMS。代价包括固定槽位上限，以及原版较慢的训练收敛和对小目标的局限。用更细的特征图补小目标细节，会增加原版对全图位置做注意力的开销。[DETR 原论文](https://arxiv.org/pdf/2005.12872)。

**Deformable DETR**（2021）让每个查询围绕参考位置，只在多尺度特征图中取少量由模型学习的采样位置，减少高分辨率特征带来的计算负担。原论文在相应设置下报告了更快收敛和更好的小目标表现。论文还探索了由编码器先生成候选、解码器再精修的两阶段变体。这个例子表明，是否用集合匹配训练与是否显式提议候选，可以各自选择。[Deformable DETR 原论文](https://arxiv.org/pdf/2010.04159)。

**RT-DETR**（2024）进一步把实时运行作为设计条件。它在混合编码器里把同尺度内的特征交互和跨尺度融合分开，只在最粗的一层做同尺度注意力，再用卷积把它和两个更细层融合。初始化查询时，它也考虑怎样减少分类分数很高、定位质量却偏低的候选。论文展示了推理时使用较少解码层来换取速度，给部署留出精度和延迟之间的调节空间。[RT-DETR 原论文](https://openaccess.thecvf.com/content/CVPR2024/papers/Zhao_DETRs_Beat_YOLOs_on_Real-time_Object_Detection_CVPR_2024_paper.pdf)。

另一条变化发生在**类别输入**。前面的闭集检测训练和部署时共用固定的类别表。Grounding DINO 将类别名或文本描述作为输入，用文本帮助选择查询并引导解码。例如可以用“靠近车门的纸箱”来定位对应目标。开放文本输入的效果仍取决于类别、描述方式和场景，应用时要按目标条件验证。[Grounding DINO 原论文](https://arxiv.org/pdf/2303.05499)。

## 8. 同一个场景用框、语义掩码和实例掩码会得到什么

两只纸箱挨在一起时，检测输出两个矩形，框可以相互重叠，也可能圈进另一只纸箱的像素或背景。语义分割给每个像素一个类别，两只箱子的可见像素共享“纸箱”标签。实例分割回答每个可见像素属于哪一只箱子，能给两只箱子画出各自的轮廓。

![两只纸箱的目标检测、语义分割和实例分割结果对比](../99_Assets%20%28资源文件%29/images/Object_Detection/05_detection_segmentation.png)

*同一场景的教学示意。左侧蓝色实线框和虚线框分别定位前后两个纸箱，框内可包含背景，图中省略检测分数。中间用同一种绿色标出纸箱类的像素。右侧的绿色和紫色掩码分别对应后面的纸箱 1 和前面的纸箱 2。*

| 任务 | 常见全监督标签 | 输出保留的几何与身份 | 典型错误与指标 |
|---|---|---|---|
| 目标检测 | 每个实例的类别与框 | 每个实例有自己的矩形 | 漏框、重复框、位置偏差，常看 box AP |
| 语义分割 | 每个像素的类别 | 像素级类别区域，同类相邻实例共享标签 | 边界外溢、前景漏分、类别错分，常看各类像素 IoU 的平均值 mIoU |
| 实例分割 | 每个实例的类别与像素掩码 | 每个实例有自己的像素区域 | 同类实例粘连、重复掩码、边缘缺失，常看 mask AP |

如果预测框与 $A$ 完全重合，box IoU 可以为 1。假设在这个 $120\,000$ 平方像素的框里，第一只纸箱可见部分只占 $80\,000$ 个像素，把框里全部像素都填成前景掩码时，mask IoU 只有 $80\,000/120\,000=2/3$。COCO 的 box AP 与 mask AP 都沿用按类按分数匹配的思路，前者以框的交并比判断定位，后者比较实例掩码。语义 mIoU 则对每一类比较该类像素集合，即使两只相邻纸箱连成一片，只要所有像素类别正确，该类 IoU 仍可为 1。[COCO 官方评估实现](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py)。

**两阶段检测怎样接上像素输出？** Mask R-CNN 沿用 Faster R-CNN 的区域提议与分类、框回归，并在区域特征上增加并行的掩码分支。框坐标落到特征图上常有小数位置，原版 RoI Pooling 会量化边界，Mask R-CNN 的 RoIAlign 通过邻近特征值的双线性插值保留更精确的空间对齐，细节在逐像素预测时尤其重要。训练时，模型用匹配实例在该区域内的真实掩码来监督像素预测。推理时，可把预测出的局部掩码映回相应检测框。[Mask R-CNN 原论文及图 2](https://arxiv.org/pdf/1703.06870#page=2) · [仓库中的 Mask R-CNN 笔记](../20_Areas%20%28应用领域%29/CV%20%28计算机视觉%29/2_CV_Models%20%28模型%29/2_Segmentation%20%28图像分割%29/Mask_R-CNN/mask_r-cnn_notes.md)。

**集合预测也能直接输出掩码。** Mask2Former 的查询预测类别和一个掩码，解码器用上一步的预测掩码限制下一层读取的特征区域。与 DETR 类似，训练采用一一匹配，空间代价此时来源于掩码差异。论文用同一架构处理语义、实例和全景分割，再通过相应的训练目标和推理规则得到不同输出。[Mask2Former 原论文](https://openaccess.thecvf.com/content/CVPR2022/papers/Cheng_Masked-Attention_Mask_Transformer_for_Universal_Image_Segmentation_CVPR_2022_paper.pdf) · [仓库中的 Mask2Former 笔记](../20_Areas%20%28应用领域%29/CV%20%28计算机视觉%29/2_CV_Models%20%28模型%29/2_Segmentation%20%28图像分割%29/Mask2Former/mask2former_paper_notes.md)。

## 9. 实践中优先排查数据和坐标

### 标注规则决定模型学到什么

先明确类别表、什么算独立实例、画可见框还是按任务定义估计完整框。遮挡是目标被图中别的物体挡住，截断是目标一部分出了图像边界，二者都需要统一的标注规则。密集但可区分的实例一般各标一个框，允许框重叠。对不可分辨的群体、极小目标、难以判断类别的区域，按数据集的约定标注、忽略或剔除，并验证读取器和评估器对这些标记的解释一致。

已确认无目标的负样本能教模型识别背景。若图中有待检目标但漏标，很多训练流程会把本该监督为前景的区域当背景。以 Ultralytics 为例，无目标图片可以省略标签文件，标注流程仍需单独记录哪些图片确实检查过。批量检查框越界、宽高非正、类别 ID、重复标注和图像配对，再抽图叠画标签，逐一看遮挡、截断、密集和极小物体。复核时同时看漏标和类别一致性，框 IoU 只能衡量已配对框的重合度。

训练、验证和测试应按各自用途划分。训练更新参数，验证用来挑模型、轮次和推理配置，测试用来估计固定方案面对独立样本的表现。相邻帧即使文件名不同也可能几乎相同，宜按视频、拍摄批次或实际样本 ID 分组，再按所需的泛化条件安排验证和测试。若目标是换相机或换场地后仍能工作，可留出相应独立来源。记录数据版本、划分与类别顺序，便于后续复核。

### 增强和部署遵守同一套几何规则

训练增强让模型看见任务允许的变化。对水平翻转，用连续边界约定时，$[x_1,x_2]$ 变为 $[W-x_2,W-x_1]$。框 $A$ 在宽 1000 的图上翻转后为 $(600,120,900,520)$。裁剪后要重新确定剩余框，并按保留面积比例或尺寸规则处理部分被裁掉的实例。只改变亮度、对比度等图像值的增强通常不改变框位置。若颜色关乎类别，或目标很小、稍缩放便难以辨认，增强幅度会影响监督是否仍然合理。用增强后的叠框图检查这些案例。[Albumentations 的检测框变换说明](https://albumentations.ai/docs/3-basic-usage/bounding-boxes-augmentations/)。

验证导出模型时，用同一批图片比较导出前后的输入与框、分数、类别。先核对 RGB/BGR、像素数值归一化、缩放与填充，再核对输出解码、坐标回映、类别映射及模型内外各自执行的后处理。性能在目标设备上量端到端延迟，包含读图、解码、预处理、模型前向、后处理和结果输出。批量吞吐与单图时延应分别记录，实时场景还可以看 P95 延迟，即约有 95% 的请求在这一时间内完成。

### 从错误选改进方向

| 看到的现象 | 优先检查什么 |
|---|---|
| 小目标经常漏检 | 原图里有多少像素，缩放后还剩多少，标注是否一致，高分辨率输入或更细特征层能否改善验证表现 |
| 拥挤画面漏检 | 原始候选里有没有该目标，分数过滤还是 NMS 移除了它 |
| 框整体平移或比例异常 | 数据格式、几何增强与框是否同步、缩放填充是否正确逆变换 |
| 反光、包装图案或固定背景频繁误报 | 类别边界、困难负样本和训练场景的覆盖 |
| 总体 AP 提升但某个场地漏检增多 | 按场地、日期、类别、尺寸或遮挡程度分层衡量验证和线上表现 |

用同一个数据划分、输入条件和评价协议比较检测器，再结合目标设备上的延迟、吞吐和内存选型。检测分数及错误分布也可能随相机、光照或物体外观改变而变化，现场抽检时可以把版本、推理配置和场景一起记录。以上归因可与 [TIDE 的检测错误类型](https://arxiv.org/pdf/2008.08115) 对照。

### 任务变化时可以沿哪些方向继续看

待检类别频繁变化时，可以参考第 7 节的文本引导检测，按现场类别和场景单独验证。长条目标倾斜且密集时，旋转框可以缩小目标周围的空余区域。若下游需要判断遮挡后可见的轮廓，可参考第 8 节，在测试数据上比较框与实例掩码各自带来的差异。视频中的持续身份需要跨帧的数据关联，可以在检测输出上接跟踪模块。

## 回看时可以用这几个问题串起流程

- 同一个物体框如何写成 COCO 和 YOLO 标注？经过 letterbox，怎么把框画回原图？
- 从锚框、特征图上的点和目标查询出发，检测头分别在学习什么？需要给几条预测或位置分配同一个标注？
- 从逐区域卷积到共享骨干，再到 RPN，前两次改动各省掉了哪一步？从 SSD 到 FCOS，哪些分配问题仍需要处理？
- 两个预测重叠，与预测和真实框重叠，在推理、训练和评价中分别会发生什么？
- 为什么同一个场景里框的位置完全正确，mask IoU 仍可能偏低？语义 mIoU 为什么看不出两个同类实例是否分开？
- 如果 AP 变化不大，但现场漏检变多，能否按分数阈值、NMS、尺寸和来源逐步定位问题？

## 来源与图示说明

本页从提供的目标检测初稿整理。纸箱场景、框坐标及其计算结果都用于教学。交并比、缩放回映、三种配对关系及检测与分割对比图均为教学示意。

| 核实的内容 | 可回查的资料 |
|---|---|
| 真实检测框、类别、分数与原始照片 | [TensorFlow Hub 检测教程](https://www.tensorflow.org/hub/tutorials/tf2_object_detection#visualizing_the_results) · [Michael Miley 的底图](https://www.flickr.com/photos/mike_miley/4678754542/) |
| 逐区域卷积、共享特征与学习区域提议 | [R-CNN](https://openaccess.thecvf.com/content_cvpr_2014/papers/Girshick_Rich_Feature_Hierarchies_2014_CVPR_paper.pdf) · [Fast R-CNN](https://openaccess.thecvf.com/content_iccv_2015/papers/Girshick_Fast_R-CNN_ICCV_2015_paper.pdf) · [Faster R-CNN](https://arxiv.org/pdf/1506.01497) |
| 密集预测的格点、锚框、多尺度特征与点到框表达 | [YOLO](https://openaccess.thecvf.com/content_cvpr_2016/papers/Redmon_You_Only_Look_CVPR_2016_paper.pdf) · [YOLOv2](https://openaccess.thecvf.com/content_cvpr_2017/papers/Redmon_YOLO9000_Better_Faster_CVPR_2017_paper.pdf) · [SSD](https://arxiv.org/pdf/1512.02325) · [FPN](https://openaccess.thecvf.com/content_cvpr_2017/papers/Lin_Feature_Pyramid_Networks_CVPR_2017_paper.pdf) · [FCOS](https://openaccess.thecvf.com/content_ICCV_2019/papers/Tian_FCOS_Fully_Convolutional_One-Stage_Object_Detection_ICCV_2019_paper.pdf) |
| 一对一配对、稀疏采样、实时编码器及文本引导 | [DETR](https://arxiv.org/pdf/2005.12872) · [Deformable DETR](https://arxiv.org/pdf/2010.04159) · [RT-DETR](https://openaccess.thecvf.com/content/CVPR2024/papers/Zhao_DETRs_Beat_YOLOs_on_Real-time_Object_Detection_CVPR_2024_paper.pdf) · [Grounding DINO](https://arxiv.org/pdf/2303.05499) |
| 分类样本失衡、框不相交时的定位损失 | [Focal Loss / RetinaNet](https://openaccess.thecvf.com/content_ICCV_2017/papers/Lin_Focal_Loss_for_ICCV_2017_paper.pdf) · [GIoU](https://arxiv.org/pdf/1902.09630) |
| 区域特征对齐、并行实例掩码与基于查询的掩码预测 | [Mask R-CNN](https://arxiv.org/pdf/1703.06870) · [Mask2Former](https://openaccess.thecvf.com/content/CVPR2022/papers/Cheng_Masked-Attention_Mask_Transformer_for_Universal_Image_Segmentation_CVPR_2022_paper.pdf) |
| 标注和几何变换、框去重 | [Ultralytics 数据格式](https://docs.ultralytics.com/datasets/detect/) · [缩放填充](https://docs.ultralytics.com/reference/data/augment/#ultralytics.data.augment.LetterBox) · [逆映射](https://docs.ultralytics.com/reference/utils/ops/#ultralytics.utils.ops.scale_boxes) · [Albumentations 框增强](https://albumentations.ai/docs/3-basic-usage/bounding-boxes-augmentations/) · [torchvision NMS](https://docs.pytorch.org/vision/stable/generated/torchvision.ops.nms.html) |
| COCO 框格式和评估协议、检测错误类型 | [COCO 数据集论文](https://arxiv.org/pdf/1405.0312) · [COCO API](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/coco.py#L335) · [COCOeval](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py) · [TIDE](https://arxiv.org/pdf/2008.08115) |
