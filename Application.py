from PyQt6.QtWidgets import QApplication, QWidget, QMainWindow, QPushButton, QFileDialog
from PyQt6.QtCore import QSize, Qt
from PyQt6.QtGui import QPixmap
from PyQt6 import uic

from Application_UI import Ui_MainWindow

import sys
import logging
logger = logging.getLogger(__name__)



def setup_logging():
    logging.basicConfig(filename='debug.log', 
                        level=logging.INFO, 
                        format='[%(asctime)s] - %(levelname)s: %(message)s')
    #logging.Formatter(fmt='[%(asctime)s] - %(levelname)s: %(message)s')



class MainWindow(QMainWindow, Ui_MainWindow):
    def __init__(self, *args, obj=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.setupUi(self)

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
            logger.info(f"Selected image: {selected_files[0]}")
        else:
            logger.info("Failed to select an image.")
            return
        
        self.open_image(selected_files[0])

    
    def open_image(self, image_path: str):
        pixmap = QPixmap(image_path)
        self.imageLabel.setPixmap(pixmap)

        # from here we pass the image to a background worker that uses the model to predict the mask
        # todo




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
