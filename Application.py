from PyQt6.QtWidgets import QApplication, QWidget, QMainWindow, QPushButton, QFileDialog
from PyQt6.QtCore import QSize, Qt, QThreadPool
from PyQt6.QtGui import QPixmap
from PyQt6 import uic

import torch

from Application_UI import Ui_MainWindow
from App.BackgroundWorker import Worker

import sys
import logging
logger = logging.getLogger(__name__)



def setup_logging():
    logging.basicConfig(filename='debug.log', 
                        level=logging.DEBUG, 
                        format='[%(asctime)s] - %(name)s -> %(levelname)-8s: %(message)s')
    
    # log to file AND on console
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    formatter = logging.Formatter(fmt='%(levelname)s: %(message)s')
    console.setFormatter(formatter)
    logging.getLogger().addHandler(console)



class MainWindow(QMainWindow, Ui_MainWindow):
    def __init__(self, *args, obj=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.setupUi(self)

        self.threadpool = QThreadPool()

        self.model_path = "Model/models/model15.pth"

        self.setFixedSize(QSize(804, 724))
        self.imageSelectBtn.clicked.connect(self.imageSelectBtn_clicked)


    def imageSelectBtn_clicked(self):
        file_dialog = QFileDialog(self)
        file_dialog.setWindowTitle("Select Image")
        file_dialog.setFileMode(QFileDialog.FileMode.ExistingFile)
        file_dialog.setViewMode(QFileDialog.ViewMode.Detail)
        file_dialog.setNameFilters([
            "Images (*.png *.jpg *.jpeg *.bmp *.gif *.webp)",
            "All files (*)"
        ])

        if file_dialog.exec():
            selected_files = file_dialog.selectedFiles()
            logger.debug(f"Selected image: {selected_files[0]}")
        else:
            logger.debug("Failed to select an image.")
            return
        
        self.open_image(selected_files[0])

    
    def open_image(self, image_path: str):
        self.show_pixmap(QPixmap(image_path))
        

        self.start_worker(image_path)
        # from here we pass the image to a background worker that uses the model to predict the mask
        # todo

    def start_worker(self, image_path):
        worker = Worker(model_path=self.model_path, 
                        image_path=image_path)

        worker.signals.error.connect(self.worker_error)
        worker.signals.result.connect(self.worker_collect_results)
        worker.signals.finished.connect(self.worker_finished)

        logger.info("Starting worker.")
        self.threadpool.start(worker)

    # worker signal connections
    def worker_error(self, err): logger.error(err)
    def worker_finished(self, n): logger.info("Worker is finished.")
    def worker_collect_results(self, res: tuple[QPixmap, torch.Tensor]):
        (pixmap, center) = res
        self.show_pixmap(pixmap)

        logger.debug(f"Returned shape center: {center}")



    def show_pixmap(self, pixmap: QPixmap):
        self.imageLabel.setPixmap(pixmap)



if __name__ == "__main__":
    setup_logging()

    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()

    logger.info("Starting program.")
    try:
        app.exec()
    except:
        logger.exception("The program exited with an exception")
    logger.info("Closing program.")
