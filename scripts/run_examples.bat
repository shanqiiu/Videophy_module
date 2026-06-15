@echo off
REM ============================================================================
REM  Quick Start: Run VideoPhy-2 evaluation on bundled examples
REM ============================================================================
conda activate videophy
cd /d "%~dp0\..\VIDEOPHY2"

echo Running SA evaluation...
python eval_runner.py --input examples/sa_pc.csv --checkpoint ../videophy_2_auto --output results/sa_result.csv --task sa

echo.
echo Running PC evaluation...
python eval_runner.py --input examples/sa_pc.csv --checkpoint ../videophy_2_auto --output results/pc_result.csv --task pc

echo.
echo Running Rule evaluation...
python eval_runner.py --input examples/rule.csv --checkpoint ../videophy_2_auto --output results/rule_result.csv --task rule

echo.
echo ============================================================================
echo  Done! Check results/ for output CSV files.
echo ============================================================================
pause
