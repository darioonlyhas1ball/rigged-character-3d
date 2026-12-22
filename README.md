# 带骨架的 3D 角色

用 Python 脚本在 Blender 里从零生成的二次元角色：建模、贴图、骨架、蒙皮权重、表情和动作都由代码完成，并配有 three.js 网页展示。

**[在线查看](https://darioonlyhas1ball.github.io/rigged-character-3d/)**

![四个动作](docs/preview.jpg)

![三视图](docs/turnaround.jpg)

## 内容

| 文件 | 用途 |
| --- | --- |
| [`docs/character.glb`](docs/character.glb) | 带骨架、动作和表情的模型，可导入 Unity、Unreal、Godot、Blender 等支持 glTF 的软件 |
| [`blender/character.blend`](blender/character.blend) | Blender 源文件（用 5.3 保存） |
| [`blender/build.py`](blender/build.py) | 生成脚本：骨架、动作、导出 |
| [`blender/character.py`](blender/character.py) | 角色各部件的形状、贴图和权重 |
| [`docs/`](docs) | 展示网页 |

## 模型参数

- 约 32 万个三角形，22 个部件，身高约 1.6 米，A 字姿势
- 61 根骨骼：躯干、四肢、脚趾、每根手指三节，另有 9 根头发骨骼
- 每个顶点最多受 4 根骨骼影响
- 表情形态键：`Blink`、`Smile`、`MouthOpen`
- 动作：`Idle`、`Wave`、`Walk`、`Dance`

卡通明暗、描边和头发摆动由网页实时计算，不包含在 GLB 里，所以在其他软件中打开时是普通材质。

## 本地运行

```sh
python3 -m http.server -d docs      # 然后打开 http://localhost:8000
```

重新生成模型（需要 Python 3.13）：

```sh
pip install bpy==5.3.1 numpy scipy
python blender/build.py
```

网页内附 [three.js](https://threejs.org) 0.188.0，MIT 许可，见 [`docs/vendor/LICENSE`](docs/vendor/LICENSE)。
