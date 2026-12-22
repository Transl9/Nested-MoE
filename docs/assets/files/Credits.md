# Nested-MoE 项目页素材与设备配置

片尾用两排设备示意不同的内存预算。服务器标单张 GPU 的显存，其他设备标选定配置的统一内存或系统内存。设备图用于说明内存预算，模型评测点来自独立的九项基准记录。

| 片中位置 | 图像与规格 | 片中标注 |
|---|---|---|
| 上 1 | [Supermicro GB300 NVL72](https://www.supermicro.com/datasheet/datasheet_SuperCluster_GB300_NVL72.pdf) · [整柜图](https://www.supermicro.com/sites/default/files/content_resources/static_resources/accelerators/nvidia/blackwell/rack-gb300-48u.png) | 288 GB / GPU |
| 上 2 | [Supermicro 液冷 HGX B200](https://www.supermicro.com/datasheet/datasheet_SuperCluster_B200_4U_Liquid_Cooled.pdf) · [五柜图](https://www.supermicro.com/sites/default/files/content_resources/static_resources/solutions/ai-supercluster/supercluster-5rack-32x-hgx-b200-8gpu-4u-liquid-cooled.png) | 180 GB / GPU |
| 上 3 | [Mac Studio M4 Max 规格](https://support.apple.com/en-ie/122211) · [Apple Newsroom](https://www.apple.com/newsroom/2025/03/apple-unveils-new-mac-studio-the-most-powerful-mac-ever/) | 128 GB |
| 上 4 | [Supermicro SYS-821GE-TNHR，H100 配置](https://www.supermicro.com/en/products/system/gpu/8u/sys-821ge-tnhr) · [产品图](https://www.supermicro.com/files_SYS/images/System/SYS-821GE-TNHR_main.jpg) | 80 GB / GPU |
| 上 5 | [NVIDIA Jetson AGX Orin 开发套件](https://developer.nvidia.com/embedded/faq) · [产品图](https://www.nvidia.com/content/nvidiaGDC/us/en_US/autonomous-machines/embedded-systems/jetson-orin/_jcr_content/root/responsivegrid/nv_container_1736846491/nv_image.coreimg.jpeg/1787666716022/jetson-agx-orin-developer-kit-assets-2c50-d-2x.jpeg) | 64 GB |
| 下 1 | [MacBook Air M4 规格](https://support.apple.com/en-la/122209) · [Apple Newsroom](https://www.apple.com/newsroom/2025/03/apple-introduces-the-new-macbook-air-with-the-m4-chip-and-a-sky-blue-color/) | 24 GB |
| 下 2 | [iPad Pro M4 规格](https://support.apple.com/en-us/119891) · [Apple Newsroom](https://www.apple.com/newsroom/2024/05/apple-unveils-stunning-new-ipad-pro-with-m4-chip-and-apple-pencil-pro/) | 16 GB |
| 下 3 | [Waveshare Jetson Orin NX 开发套件](https://www.waveshare.com/product/ai/boards-kits/jetson-orin-nx-16g-dev-kit.htm) · [产品图](https://www.waveshare.com/media/catalog/product/cache/1/image/800x800/9df78eab33525d08d6e5fb8d27136e95/j/e/jetson-orin-nx-16g-dev-kit-2_27.jpg) · [NVIDIA 模组规格](https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-orin/) | 16 GB |
| 下 4 | [Galaxy Z Fold6](https://news.samsung.com/global/samsung-galaxy-z-fold-6-and-z-flip-6-elevate-galaxy-ai-to-new-heights) · [产品图](https://api.samsungmobilepress.com/media-assets/galaxy-z-fold6) | 12 GB |
| 下 5 | [Galaxy S25](https://news.samsung.com/sg/samsung-galaxy-s25-series-sets-the-standard-of-ai-phone-as-a-true-ai-companion) · [产品图](https://api.samsungmobilepress.com/media-assets/galaxy-s25) | 12 GB |

沿用 Nested-MoE 影片工程的矢量标志、Eurostile 轮廓字和产品图。GLM 模型使用 [Z.ai 官方 GitHub 组织](https://github.com/zai-org) 的[黑底白 Z 头像](https://avatars.githubusercontent.com/u/223098841)，与 [Z.ai 官网图标](https://z-cdn.chatglm.cn/z-ai/static/logo.svg) 的标识一致。Qwen 和 DeepSeek 的图形来自 [Lobe Icons](https://github.com/lobehub/lobe-icons)，原许可见 [LobeIcons-LICENSE.txt](../marks/LICENSE)。英文合成旁白沿用 [Kokoro](https://huggingface.co/hexgrad/Kokoro-82M) 声线。阵列动画、曲线与配乐由本地脚本生成。


网页展示两条来自论文附录的诊断样例，使用投稿补充页面中的草莓和镜面反射插图，原题、所用层宽与训练步数和预印本附录一致。
