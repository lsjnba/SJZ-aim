"""统一桌面下拉控件：充足留白、屏幕内展开、长文本省略及悬停全文。"""
from PySide6.QtCore import Qt,QSize,QPointF
from PySide6.QtGui import QColor,QPen
from PySide6.QtWidgets import (QComboBox,QListView,QStyledItemDelegate,QStyle,
                              QStyleOptionComboBox,QStylePainter,QToolTip)

class PaddedItemDelegate(QStyledItemDelegate):
    def sizeHint(self,option,index):
        base=super().sizeHint(option,index)
        return QSize(base.width()+32,max(40,base.height()+18))
    def paint(self,painter,option,index):
        painter.save()
        selected=bool(option.state & QStyle.StateFlag.State_Selected)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor('#2a5059' if selected else '#172333'))
        painter.drawRoundedRect(option.rect.adjusted(3,2,-3,-2),5,5)
        painter.setFont(option.font)
        painter.setPen(QColor('#f0fffb' if selected else '#d8e3f1'))
        box=option.rect.adjusted(14,7,-14,-7)
        text=option.fontMetrics.elidedText(str(index.data() or ''),Qt.TextElideMode.ElideRight,box.width())
        painter.drawText(box,Qt.AlignmentFlag.AlignLeft|Qt.AlignmentFlag.AlignVCenter,text)
        painter.restore()
    def helpEvent(self,event,view,option,index):
        if index.isValid():
            QToolTip.showText(event.globalPos(),str(index.data(Qt.ItemDataRole.ToolTipRole) or index.data()),view)
            return True
        return super().helpEvent(event,view,option,index)

class SpaciousComboBox(QComboBox):
    def __init__(self,parent=None):
        super().__init__(parent)
        view=QListView(self);view.setUniformItemSizes(True);view.setSpacing(1)
        view.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setView(view);self.setItemDelegate(PaddedItemDelegate(self))
        self.setMinimumHeight(40);self.setMinimumContentsLength(8)
        self.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.setMaxVisibleItems(10)
        self.currentTextChanged.connect(self.setToolTip)
    def addItem(self,*args,**kwargs):
        super().addItem(*args,**kwargs)
        index=self.count()-1
        self.setItemData(index,self.itemText(index),Qt.ItemDataRole.ToolTipRole)
    def addItems(self,texts):
        for text in texts:self.addItem(text)
    def showPopup(self):
        screen=self.screen();maximum=screen.availableGeometry().width()-40 if screen else 1000
        width=max([self.width(),*(self.fontMetrics().horizontalAdvance(self.itemText(i))+48 for i in range(self.count()))])
        self.view().setMinimumWidth(min(maximum,width))
        for i in range(self.count()):self.setItemData(i,self.itemText(i),Qt.ItemDataRole.ToolTipRole)
        super().showPopup()
        popup=self.view().window()
        popup.setObjectName("comboPopupShell")
        popup.setStyleSheet("QFrame#comboPopupShell { background:#172333; border:1px solid #49617b; }")
    def paintEvent(self,event):
        painter=QStylePainter(self);option=QStyleOptionComboBox();self.initStyleOption(option)
        rect=self.style().subControlRect(QStyle.ComplexControl.CC_ComboBox,option,QStyle.SubControl.SC_ComboBoxEditField,self)
        option.currentText=self.fontMetrics().elidedText(option.currentText,Qt.TextElideMode.ElideRight,max(10,rect.width()-10))
        painter.drawComplexControl(QStyle.ComplexControl.CC_ComboBox,option)
        painter.drawControl(QStyle.ControlElement.CE_ComboBoxLabel,option)
        painter.setPen(QPen(QColor("#b5cddd"),1.5))
        cx,cy=self.width()-17,self.height()/2
        painter.drawLine(QPointF(cx-4,cy-2),QPointF(cx,cy+2))
        painter.drawLine(QPointF(cx,cy+2),QPointF(cx+4,cy-2))


class CurvePreview(__import__('PySide6.QtWidgets',fromlist=['QWidget']).QWidget):
    def __init__(self,parent=None):
        super().__init__(parent);self.kind="min_jerk";self.strength=1.0;self.setMinimumHeight(180)
    def set_curve(self,kind,strength):self.kind=kind;self.strength=strength;self.update()
    def paintEvent(self,event):
        from PySide6.QtGui import QPainter,QPainterPath
        from .humanize import curve_progress
        painter=QPainter(self);painter.setRenderHint(QPainter.Antialiasing)
        box=self.rect().adjusted(42,12,-20,-32);painter.fillRect(box,QColor("#142236"))
        painter.setPen(QPen(QColor("#30445c"),1))
        for i in range(5):
            x=box.left()+box.width()*i/4;y=box.bottom()-box.height()*i/4
            painter.drawLine(QPointF(x,box.top()),QPointF(x,box.bottom()));painter.drawLine(QPointF(box.left(),y),QPointF(box.right(),y))
        painter.setPen(QPen(QColor("#708096"),1,Qt.DashLine));painter.drawLine(box.bottomLeft(),box.topRight())
        path=QPainterPath();path.moveTo(box.left(),box.bottom())
        for i in range(1,101):
            u=i/100;path.lineTo(box.left()+u*box.width(),box.bottom()-curve_progress(u,self.kind,self.strength)*box.height())
        painter.setPen(QPen(QColor("#79dfc5"),3));painter.drawPath(path)
        painter.setPen(QColor("#afc2d7"));painter.drawText(4,20,"进度");painter.drawText(box.right()-60,self.height()-6,"时间 →")
        painter.end()
