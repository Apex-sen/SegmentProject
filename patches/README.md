# VPTTA 上游 OPTIC 复现实验补丁

`vptta-optic-local.patch` 记录本项目对上游 OPTIC 的训练、Source Only 评估、运行入口和本地数据转换脚本的修改。基准提交为 `7e0a3776100d1350cd2bd0c9c3431522c5940027`。 [VPTTA 上游代码](https://github.com/Chen-Ziyang/VPTTA/tree/7e0a3776100d1350cd2bd0c9c3431522c5940027)

在项目根目录运行以下命令可在新的本地副本上应用补丁。上游仓库的代码按其 MIT 许可分发。

```powershell
git clone https://github.com/Chen-Ziyang/VPTTA.git VPTTA/VPTTA
git -C VPTTA/VPTTA checkout --detach 7e0a3776100d1350cd2bd0c9c3431522c5940027
$patchFile = (Resolve-Path patches/vptta-optic-local.patch).Path
git -C VPTTA/VPTTA apply --check $patchFile
git -C VPTTA/VPTTA apply $patchFile
```
