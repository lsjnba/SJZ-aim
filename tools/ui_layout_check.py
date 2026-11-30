"""验证模块分离、常驻控制、长列表留白及小屏布局；不连接硬件。"""
from pathlib import Path
import sys,json,time,tempfile
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from PySide6.QtWidgets import QApplication,QStyleOptionViewItem,QScrollArea
from PySide6.QtTest import QTest
from src.config import load
from src.games import ROOT
import app_main

def main():
    app=QApplication([]);app.setStyle('Fusion');cfg=load(ROOT/'configs/config.yaml')
    for k,v in [('capture.backend','mock'),('detect.backend','mock'),('output.backend','null'),('hotkey.backend','none')]:cfg.set_path(k,v)
    w=app_main.MainWindow(cfg,auto_start=False);w.resize(1440,900);w.show();app.processEvents()
    expected=['瞄准参数','模型管理','设备与输入','运行状态']
    assert [w.settings_tabs.tabText(i) for i in range(w.settings_tabs.count())]==expected
    assert w.aim_tabs.count()==7 and "后坐补偿" in [w.aim_tabs.tabText(i) for i in range(w.aim_tabs.count())]
    # 0.3.0鼠标输入子页有意使用局部滚动；约束的是不能把主页面/常驻预览包进全局长滚动。
    for widget in (w.settings_tabs, w.toolbar, w.view):
        parent = widget.parentWidget()
        while parent is not None:
            assert not isinstance(parent, QScrollArea), "主页面与常驻控制不得置于全局滚动容器"
            parent = parent.parentWidget()
    output=ROOT/'reports/local/ui_layout';output.mkdir(parents=True,exist_ok=True)
    w.start_pipe(background=False);w.chk_sim.setChecked(True);pipeline=w.pipe
    for _ in range(10):app.processEvents();w.on_tick();QTest.qWait(20)
    for i in range(4):
        w.settings_tabs.setCurrentIndex(i);app.processEvents();assert w.toolbar.isVisible() and w.view.isVisible() and w.pipe is pipeline
        assert w.grab().save(str(output/f'page_{i}.png'))
    w.settings_tabs.setCurrentIndex(0)
    for i in range(w.aim_tabs.count()):
        w.aim_tabs.setCurrentIndex(i);app.processEvents();assert w.pipe is pipeline
    w.aim_tabs.setCurrentIndex(0);app.processEvents()
    assert w.grab().save(str(ROOT/'docs/ui.png'))
    w.settings_tabs.setCurrentIndex(1);app.processEvents();w.cb_model.showPopup();app.processEvents()
    view=w.cb_model.view();option=QStyleOptionViewItem()
    sizes=[w.cb_model.itemDelegate().sizeHint(option,w.cb_model.model().index(i,0)).height() for i in range(w.cb_model.count())]
    assert min(sizes)>=40 and all(w.cb_model.itemData(i,3) for i in range(w.cb_model.count()))
    for i in range(w.cb_model.count()):
        model=w.registry.get(w.cb_model.itemData(i),game_id=w.cb_game.currentData())
        assert model.name in w.cb_model.itemData(i,3), "悬停提示必须保留完整模型名称"
    assert view.window().grab().save(str(ROOT/'docs/ui-model-dropdown.png'));w.cb_model.hidePopup()
    assert w.grab().save(str(ROOT/'docs/ui-models.png'))
    w.resize(1280,800);w.settings_tabs.setCurrentIndex(0);app.processEvents();assert (w.width(),w.height())==(1280,800)
    assert w.grab().save(str(output/'small.png'))
    w.emergency_stop();assert w.pipe.keys.paused and not w.pipe._firing and not w.chk_sim.isChecked()
    w.stop_pipe();w.close()
    print(json.dumps({'module_tabs':expected,'aim_subtabs':7,'no_global_long_scroll':True,'switching_tabs_keeps_pipeline':True,'popup_min_row_height':min(sizes),'popup_full_text_tooltips':True,'small_window':[1280,800],'emergency_releases_output':True,'hardware_output_used':False},ensure_ascii=False));return 0
if __name__=='__main__':raise SystemExit(main())
