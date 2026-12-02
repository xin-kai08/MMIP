"""固定資料已隨專案交付；此入口只檢查，不重新產生或覆寫測試集與 Notebook。"""
from pathlib import Path
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from other_code import quiz1


if __name__ == '__main__':
    print(quiz1.validate_data())
    print('正式資料與提示詞已固定；此檢查不載入模型，不修改資料或 Notebook。')
