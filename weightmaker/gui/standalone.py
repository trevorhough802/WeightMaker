"""Run just the Augment and Train tabs: ``python -m weightmaker.gui.standalone``.

The full app (video, annotation, dataset tabs) lives in weightmaker.app; this
launcher is for using or testing these two tabs on their own.
"""
import sys

from PySide6.QtWidgets import QApplication, QMainWindow, QTabWidget

from .augment_tab import AugmentTab
from .train_tab import TrainTab


def main() -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    win = QMainWindow()
    win.setWindowTitle("WeightMaker: augment and train")
    tabs = QTabWidget()
    aug, train = AugmentTab(), TrainTab()
    tabs.addTab(aug, "Augment")
    tabs.addTab(train, "Train")
    aug.picker.changed.connect(train.picker.edit.setText)
    aug.picker.changed.connect(train._dataset_changed)
    win.setCentralWidget(tabs)
    win.resize(1400, 900)
    win.show()
    if len(sys.argv) > 1:
        aug.set_dataset(sys.argv[1])
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
