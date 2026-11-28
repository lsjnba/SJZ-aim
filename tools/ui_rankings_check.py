"""真实分游戏榜单对话框离屏验证；不连接任何输入/输出硬件。"""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from PySide6.QtWidgets import QApplication,QDialog,QTableWidget
from PySide6.QtCore import QTimer
from src.config import load
from src.games import ROOT
import app_main

def main():
    app=QApplication([]);cfg=load(ROOT/'configs/config.yaml');cfg.set_path('hotkey.backend','none');w=app_main.MainWindow(cfg,auto_start=False);w.show();app.processEvents();doc=json.loads((ROOT/'models/rankings.json').read_text());checks=[]
    for game in doc['games']:
        w._select_by_data(w.cb_game,game['game_id']);assert w.cb_model.count()==len(game['retained'])<=10
        def capture(game=game):
            dialog=app.activeModalWidget();assert isinstance(dialog,QDialog)
            table=dialog.findChild(QTableWidget);assert table.rowCount()==len(game['retained'])
            for row,model in enumerate(game['retained']):
                assert table.item(row,4).text()=='待标注' and table.item(row,5).text()=='待标注'
                if any(f['source'].endswith('claim_only') for f in model.get('features',[])):assert '素材声明，未实测' in table.item(row,6).text()
            path=ROOT/'reports/local'/f"rankings_{game['game_id']}.png";path.parent.mkdir(parents=True,exist_ok=True);assert dialog.grab().save(str(path))
            if game['game_id']=='apex':assert dialog.grab().save(str(ROOT/'docs/rankings-apex.png'))
            checks.append({'game':game['game_id'],'rows':len(game['retained']),'ground_truth_not_fabricated':True});dialog.accept()
        QTimer.singleShot(80,capture);w.show_rankings()
    w.close();print(json.dumps({'dialogs':checks,'hardware_output_used':False},ensure_ascii=False));return 0
if __name__=='__main__':raise SystemExit(main())
