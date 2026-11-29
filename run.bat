@echo off
chcp 65001 >nul
echo ============================================================
echo   HDI-Net v2: 草药-药物相互作用预测 一键运行
echo ============================================================
echo.

CALL conda.bat activate yjtorch01

echo [Step 1/3] 数据清洗: DDID原始数据 → database/
echo ------------------------------------------------------------
python clean_ddid.py
if errorlevel 1 (
    echo 错误: 数据清洗失败！请检查 DDID/ 目录是否存在原始数据
    pause
    exit /b 1
)
echo.

echo [Step 2/3] 特征预处理: database/ → dataset/
echo ------------------------------------------------------------
python preprocess.py
if errorlevel 1 (
    echo 错误: 特征预处理失败！
    pause
    exit /b 1
)
echo.

echo [Step 3/3] 模型训练（3 个随机种子，每个训练 1000 轮）
echo ------------------------------------------------------------
python train.py
if errorlevel 1 (
    echo 错误: 模型训练失败！
    pause
    exit /b 1
)

echo.
echo ============================================================
echo   全部完成！
echo   各次模型: runs\cmvga-*\seed_*\checkpoint.pt
echo   三次测试指标的平均值: results.json
echo ============================================================
pause
