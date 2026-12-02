#!/usr/bin/env python
# coding: utf-8

import sys
from pathlib import Path
import pandas as pd
import numpy as np

import matplotlib as mpl
import matplotlib.cm as cm
from matplotlib.widgets import PolygonSelector
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib_scalebar.scalebar import ScaleBar

from PyQt5.QtWidgets import (QApplication, QWidget, QLabel, QPushButton, QVBoxLayout, QFileDialog,
QGridLayout, QMainWindow, QAction, QMenu, QListWidget, QListWidgetItem, QDialog, QSizePolicy,
QTableWidget, QTableWidgetItem, QLineEdit, QComboBox, QHBoxLayout, QMessageBox, QToolBar)
from PyQt5.QtCore import Qt, QPoint, QRect
from PyQt5 import QtCore, QtGui, QtWidgets

import geopandas as gpd
from zmapio import ZMAPGrid
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

ASSETS = Path(__file__).resolve().parent / "assets"


class GrdFileViewer(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("GeoAI")
        self.setWindowIcon(QtGui.QIcon(str(ASSETS / 'icon.ico')))

        self.excel_data_SS = None
        self.excel_data_prog = None
        self.selected_column_SS = None
        self.selected_column_prog = None
        self.vmin = None
        self.vmax = None
        self.cmap = 'viridis'
        self.excel_data_ss = None
        self.X_train = None
        self.X_test = None
        self.X_train_scaled = None
        self.X_test_scaled = None
        self.y_train = None
        self.colorbar = None
        self.zoom_level = 1
        cmaps = {}
        self.zmap_files = []

        # Main menu
        menubar = self.menuBar()
        file_menu_1 = menubar.addMenu('Load Data')
        file_menu_2 = menubar.addMenu('View Data')
        file_menu_3 = menubar.addMenu('Visualization')
        file_menu_4 = menubar.addMenu('Statistics')
        file_menu_5 = menubar.addMenu('Train and Test')
        file_menu_6 = menubar.addMenu('Machine Learning')
        file_menu_7 = menubar.addMenu("Fit and Predict")


        self.file_names_widget = QWidget()
        self.file_names_layout = QVBoxLayout()
        self.file_names_list = QListWidget()
        self.file_names_layout.addWidget(self.file_names_list)
        self.file_names_widget.setLayout(self.file_names_layout)
        self.data_loading_widget = QWidget()
        self.data_loading_layout = QVBoxLayout()
        self.data_loading_widget.setLayout(self.data_loading_layout)


        self.buttons_widget = QWidget()
        self.buttons_layout = QGridLayout()

        main_layout = QVBoxLayout()
        main_layout.addWidget(self.buttons_widget)
        main_layout.addWidget(self.file_names_widget)

        self.plot_widget = QWidget()
        self.plot_layout = QVBoxLayout()
        self.plot_widget.setLayout(self.plot_layout)

        self.figure = Figure()
        self.figure, self.axes = plt.subplots(figsize=(9,9))
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.plot_layout.addWidget(self.canvas)

        self.control_widget = QWidget()
        self.control_layout = QVBoxLayout()
        self.control_widget.setLayout(self.control_layout)
        self.control_layout.addWidget(self.data_loading_widget)

        main_layout = QHBoxLayout()
        main_layout.addWidget(self.plot_widget)
        main_layout.addWidget(self.control_widget)
        central_widget = QWidget()
        central_widget.setLayout(main_layout)
        self.setCentralWidget(central_widget)


        self.load_excel_SS_action = QAction('Load Training Dataset', self)
        self.load_excel_SS_action.triggered.connect(self.load_SS_excel_file)
        file_menu_1.addAction(self.load_excel_SS_action)
        self.load_excel_prog_action = QAction('Load Prediction Dataset', self)
        self.load_excel_prog_action.triggered.connect(self.load_Prog_excel_file)
        file_menu_1.addAction(self.load_excel_prog_action)


        self.load_zmap_button = QAction('Load ZMAP Grid')
        self.load_zmap_button.triggered.connect(self.load_zmap_data)
        file_menu_1.addAction(self.load_zmap_button)


        self.view_zmap_button = QAction('Browse ZMAP Grids')
        self.view_zmap_button.triggered.connect(self.show_column_selection)
        file_menu_1.addAction(self.view_zmap_button)


        self.zmap_file_list = QListWidget()
        self.zmap_file_list.itemClicked.connect(self.visualize_zmap_file)
        self.data_loading_layout.addWidget(self.zmap_file_list)


        self.show_data_SS_action = QAction('View Training Data', self)
        self.show_data_SS_action.triggered.connect(self.show_data_SS)
        self.show_data_SS_action.setEnabled(False)
        file_menu_2.addAction(self.show_data_SS_action)


        self.show_data_prog_action = QAction('View Prediction Data', self)
        self.show_data_prog_action.triggered.connect(self.show_data_prog)
        self.show_data_prog_action.setEnabled(False)
        file_menu_2.addAction(self.show_data_prog_action)


        self.select_column_button_SS = QAction('Visualize Training Data', self)
        self.select_column_button_SS.triggered.connect(self.select_column_SS)
        file_menu_3.addAction(self.select_column_button_SS)
        self.select_column_button_prog = QAction('Visualize Prediction Data', self)
        self.select_column_button_prog.triggered.connect(self.select_column_prog)
        file_menu_3.addAction(self.select_column_button_prog)


        self.show_stats_button_SS = QAction('Training Data Statistics', self)
        self.show_stats_button_SS.triggered.connect(self.show_stats_SS)
        file_menu_4.addAction(self.show_stats_button_SS)
        self.show_stats_button_prog = QAction('Prediction Data Statistics', self)
        self.show_stats_button_prog.triggered.connect(self.show_stats_prog)
        file_menu_4.addAction(self.show_stats_button_prog)


        self.vmin_input = QLineEdit()
        self.vmin_input.setPlaceholderText('Minimum Value')
        self.control_layout.addWidget(self.vmin_input)


        self.vmax_input = QLineEdit()
        self.vmax_input.setPlaceholderText('Maximum Value')
        self.control_layout.addWidget(self.vmax_input)


        self.cmap_combo = QComboBox()
        self.cmap_combo.setGeometry(QtCore.QRect(200, 200, 50, 50))
        self.cmap_combo.setEditable(False)
        self.cmap_combo.setIconSize(QtCore.QSize(256, 20))
        self.cmap_combo.setDuplicatesEnabled(False)
        self.cmap_combo.setFrame(False)
        self.control_layout.addWidget(self.cmap_combo)


        icon = QtGui.QIcon()
        Item1 = QtGui.QPixmap(str(ASSETS / 'scales/hsv.jpg'))
        icon.addPixmap(Item1.scaled(11000, 800), QtGui.QIcon.Normal, QtGui.QIcon.Off)
        self.cmap_combo.addItem(icon, "")
        self.cmap_combo.setItemText(0, "hsv")

        icon1 = QtGui.QIcon()
        Item2 = QtGui.QPixmap(str(ASSETS / 'scales/seismic.jpg'))
        icon1.addPixmap(Item2.scaled(11000, 800), QtGui.QIcon.Normal, QtGui.QIcon.Off)
        self.cmap_combo.addItem(icon1, "")
        self.cmap_combo.setItemText(1, "seismic")

        icon2 = QtGui.QIcon()
        Item3 = QtGui.QPixmap(str(ASSETS / 'scales/twilight.jpg'))
        icon2.addPixmap(Item3.scaled(11000, 800), QtGui.QIcon.Normal, QtGui.QIcon.Off)
        self.cmap_combo.addItem(icon2, "")
        self.cmap_combo.setItemText(2, "twilight")

        icon3 = QtGui.QIcon()
        Item4 = QtGui.QPixmap(str(ASSETS / 'scales/twilight_shifted.jpg'))
        icon3.addPixmap(Item4.scaled(11000, 800), QtGui.QIcon.Normal, QtGui.QIcon.Off)
        self.cmap_combo.addItem(icon3, "")
        self.cmap_combo.setItemText(3, "twilight_shifted")

        icon4 = QtGui.QIcon()
        Item5 = QtGui.QPixmap(str(ASSETS / 'scales/bwr.jpg'))
        icon4.addPixmap(Item5.scaled(11000, 800), QtGui.QIcon.Normal, QtGui.QIcon.Off)
        self.cmap_combo.addItem(icon4, "")
        self.cmap_combo.setItemText(4, "bwr")

        icon5 = QtGui.QIcon()
        Item6 = QtGui.QPixmap(str(ASSETS / 'scales/colorwarm.jpg'))
        icon5.addPixmap(Item6.scaled(11000, 800), QtGui.QIcon.Normal, QtGui.QIcon.Off)
        self.cmap_combo.addItem(icon5, "")
        self.cmap_combo.setItemText(5, "coolwarm")

        icon6 = QtGui.QIcon()
        Item7 = QtGui.QPixmap(str(ASSETS / 'scales/gist_rainbow.jpg'))
        icon6.addPixmap(Item7.scaled(11000, 800), QtGui.QIcon.Normal, QtGui.QIcon.Off)
        self.cmap_combo.addItem(icon6, "")
        self.cmap_combo.setItemText(6, "gist_rainbow")

        icon7 = QtGui.QIcon()
        Item8 = QtGui.QPixmap(str(ASSETS / 'scales/rainbow.jpg'))
        icon7.addPixmap(Item8.scaled(11000, 800), QtGui.QIcon.Normal, QtGui.QIcon.Off)
        self.cmap_combo.addItem(icon7, "")
        self.cmap_combo.setItemText(7, "rainbow")

        icon8 = QtGui.QIcon()
        Item9 = QtGui.QPixmap(str(ASSETS / 'scales/terrain.jpg'))
        icon8.addPixmap(Item9.scaled(11000, 800), QtGui.QIcon.Normal, QtGui.QIcon.Off)
        self.cmap_combo.addItem(icon8, "")
        self.cmap_combo.setItemText(8, "terrain")

        icon9 = QtGui.QIcon()
        Item10 = QtGui.QPixmap(str(ASSETS / 'scales/ocean.jpg'))
        icon9.addPixmap(Item10.scaled(11000, 800), QtGui.QIcon.Normal, QtGui.QIcon.Off)
        self.cmap_combo.addItem(icon9, "")
        self.cmap_combo.setItemText(9, "ocean")

        icon10 = QtGui.QIcon()
        Item11 = QtGui.QPixmap(str(ASSETS / 'scales/tab20c.jpg'))
        icon10.addPixmap(Item11.scaled(11000, 800), QtGui.QIcon.Normal, QtGui.QIcon.Off)
        self.cmap_combo.addItem(icon10, "")
        self.cmap_combo.setItemText(10, "tab20c")


        self.title_input = QLineEdit()
        self.title_input.setPlaceholderText('Map Title')
        self.control_layout.addWidget(self.title_input)


        self.cbar_label_input = QLineEdit()
        self.cbar_label_input.setPlaceholderText('Colorbar Label')
        self.control_layout.addWidget(self.cbar_label_input)


        self.ok_button = QPushButton('Apply')
        self.ok_button.clicked.connect(self.visualize_zmap_file)
        self.control_layout.addWidget(self.ok_button)


        self.train_test_split_action = QAction("train_test_split", self)
        self.train_test_split_action.triggered.connect(self.train_test_split_dialog)
        file_menu_5.addAction(self.train_test_split_action)

        self.normalize_data_action = QAction('Standardize Data', self)
        self.normalize_data_action.triggered.connect(self.normalize_data)
        file_menu_6.addAction(self.normalize_data_action)

        self.plot_train_test_button = QPushButton('Plot Training and Test Points')
        self.plot_train_test_button.clicked.connect(self.plot_train_test_points)
        self.control_layout.addWidget(self.plot_train_test_button)

        self.xgboost_action = QAction("XGBoost", self)
        self.xgboost_action.triggered.connect(self.xgboost_dialog)
        file_menu_6.addAction(self.xgboost_action)

        self.fit_predict_xgboost_action = QAction("fit_predict_XGBoost", self)
        self.fit_predict_xgboost_action.triggered.connect(self.fit_predict_xgboost_dialog)
        file_menu_7.addAction(self.fit_predict_xgboost_action)


        toolbar = QToolBar("Tools")
        self.addToolBar(Qt.TopToolBarArea, toolbar)

        reset_icon = QtGui.QIcon(str(ASSETS / 'reset.png'))
        self.reset_action = QAction(reset_icon, 'Reset View', self)
        self.reset_action.triggered.connect(self.reset_zoom)
        toolbar.addAction(self.reset_action)

        self.canvas.mpl_connect('button_press_event', self.on_press)
        self.canvas.mpl_connect('button_release_event', self.on_release)
        self.canvas.mpl_connect('motion_notify_event', self.on_motion)
        self.start_point = None
        self.rect = None
        self.rect_patch = None

    def load_SS_excel_file(self):
        file_name, _ = QFileDialog.getOpenFileName(self, 'Select Training Workbook', "", "Excel Files (*.xlsx *.xls)")
        if file_name:
            self.excel_data_SS = pd.read_excel(file_name)
            self.show_stats_button_SS.setEnabled(True)
            self.select_column_button_SS.setEnabled(True)
            self.show_data_SS_action.setEnabled(True)

    def load_Prog_excel_file(self):
        file_name, _ = QFileDialog.getOpenFileName(self, 'Select Prediction Workbook', "", "Excel Files (*.xlsx *.xls)")
        if file_name:
            self.excel_data_prog = pd.read_excel(file_name)
            self.show_stats_button_prog.setEnabled(True)
            self.select_column_button_prog.setEnabled(True)
            self.show_data_prog_action.setEnabled(True)

    def load_zmap_data(self):
        file_path, _ = QFileDialog.getOpenFileName(self, 'Load ZMAP Grid', "", "Zmap files (*.dat)")
        if file_path:
            self.zmap_files.append(file_path)
            self.zmap_file_list.addItem(QListWidgetItem(file_path))

    def show_column_selection(self):
        dialog = ColumnSelectionDialogZmap(self.zmap_files, self.canvas, self.figure)
        dialog.exec_()

    def visualize_zmap_file(self, item):
        try:
            vmin = float(self.vmin_input.text()) if self.vmin_input.text() else None
            vmax = float(self.vmax_input.text()) if self.vmax_input.text() else None
            norm = mpl.colors.Normalize(vmin=self.vmin, vmax=self.vmax)
            cmap = self.cmap_combo.currentText()
            cmap = mpl.colormaps[cmap]
            title = (self.title_input.text()) if self.title_input.text() else None
            cbar_label = (self.cbar_label_input.text()) if self.cbar_label_input.text() else None
        except ValueError:
            print('Invalid input')
            return

        self.vmin = vmin
        self.vmax = vmax
        self.cmap = cmap

        file_path = item.text()
        z_obj = ZMAPGrid(file_path)
        self.figure.clear()
        self.axes = self.figure.add_subplot(111)
        plot = z_obj.plot(cmap=self.cmap, vmin=self.vmin, vmax=self.vmax)
        if title:
            self.axes.set_title(title)
        self.colorbar = self.figure.colorbar(plot, ax = self.axes)
        if cbar_label:
            self.colorbar.set_label(cbar_label, rotation=270, labelpad=10)
        scalebar = ScaleBar(1, "m", length_fraction=0.2, height_fraction=0.04, location='lower left')
        self.axes.add_artist(scalebar)
        self.canvas.draw()
        plt.tight_layout()

    def select_column_SS(self):
        if self.excel_data_SS is not None:

            dialog = ColumnSelectionDialog(self.excel_data_SS.columns[2:])
            if dialog.exec_() == QDialog.Accepted:
                self.selected_column_SS = dialog.selected_column
                self.visualize_excel_data_SS()

    def select_column_prog(self):
        if self.excel_data_prog is not None:

            dialog = ColumnSelectionDialog(self.excel_data_prog.columns[2:])
            if dialog.exec_() == QDialog.Accepted:
                self.selected_column_prog = dialog.selected_column
                self.visualize_excel_data_prog()

    def visualize_excel_data_SS(self):
        if self.excel_data_SS is not None and self.selected_column_SS is not None:
            gdf_SS = gpd.GeoDataFrame(geometry=gpd.points_from_xy(
                    self.excel_data_SS.iloc[:, 0], self.excel_data_SS.iloc[:, 1]),crs='epsg:4326')
            gdf_SS[self.selected_column_SS] = self.excel_data_SS[self.selected_column_SS]
            dialog = DataVisualizationDialog(gdf_SS, self.selected_column_SS)
            dialog.exec_()

    def visualize_excel_data_prog(self):
        if self.excel_data_prog is not None and self.selected_column_prog is not None:
            gdf_prog = gpd.GeoDataFrame(geometry=gpd.points_from_xy(
                    self.excel_data_prog.iloc[:, 0], self.excel_data_prog.iloc[:, 1]),crs='epsg:4326')
            gdf_prog[self.selected_column_prog] = self.excel_data_prog[self.selected_column_prog]
            dialog = DataVisualizationDialog(gdf_prog, self.selected_column_prog)
            dialog.exec_()

    def show_stats_SS(self):
        if self.excel_data_SS is not None:
            dialog = StatsVisualizationDialog(self.excel_data_SS)
            dialog.exec_()

    def show_stats_prog(self):
        if self.excel_data_prog is not None:
            dialog = StatsVisualizationDialog(self.excel_data_prog)
            dialog.exec_()

    def show_data_SS(self):
        if self.excel_data_SS is not None:
            dialog = DataViewerDialog(self.excel_data_SS)
            dialog.exec_()

    def show_data_prog(self):
        if self.excel_data_prog is not None:
            dialog = DataViewerDialog(self.excel_data_prog)
            dialog.exec_()

    def train_test_split_dialog(self):
        dialog = TrainTestSplitDialog(self)
        if dialog.exec_():
            test_size = dialog.test_size_input.text()
            if test_size:
                try:
                    test_size = float(test_size)
                    if 0 <= test_size <= 100:
                        if self.excel_data_SS is not None:
                            X = self.excel_data_SS.iloc[:, :-1]
                            y = self.excel_data_SS.iloc[:, -1]
                            self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
                                X, y, test_size=test_size/100, random_state=42)
                            print("Train:", self.X_train.shape, self.y_train.shape)
                            print("Test:", self.X_test.shape, self.y_test.shape)
                            QMessageBox.information(
                                self,
                                'Train/Test Split',
                                f'Split into training and test sets.\n'
                                f'Test share: {test_size}\n'
                                f'Training shapes (X, y): {(self.X_train.shape, self.y_train.shape)}\n'
                                f'Test shapes (X, y): {(self.X_test.shape, self.y_test.shape)}')
                        else:
                            QMessageBox.warning(self, 'Error', 'Load a training dataset first.')
                    else:
                        QtWidgets.QMessageBox.warning(self, 'Error', 'Enter a percentage between 0 and 100.')
                except ValueError:
                    QtWidgets.QMessageBox.warning(self, 'Error', 'Enter a valid number.')

    def normalize_data(self):
        if self.X_train is not None and self.X_test is not None:
            scaler = StandardScaler()
            self.X_train_scaled = scaler.fit_transform(self.X_train)
            self.X_test_scaled = scaler.transform(self.X_test)
            QMessageBox.information(self, 'Standardization', 'Data standardized successfully.')
        else:
            QMessageBox.warning(self, 'Error', 'Split the data into training and test sets first.')

    def _get_param_range(self, min_input, max_input, step_input, data_type):
        if min_input.text() and max_input.text() and step_input.text():
            try:
                if data_type == int:
                    return np.arange(int(min_input.text()), int(max_input.text()) + 1, int(step_input.text()))
                elif data_type == float:
                    return np.arange(float(min_input.text()), float(max_input.text()) + float(step_input.text()), float(step_input.text()))
                elif data_type == str:
                    return [min_input.text(), max_input.text()]
            except ValueError:
                QMessageBox.warning(self, 'Error', 'Invalid range')
                return None
        else:
            return None

    def xgboost_dialog(self):
        dialog = XGBoostDialog(self)
        if dialog.exec_():

            param_grid = {
                'n_estimators': self._get_param_range(dialog.n_estimators_min_input, dialog.n_estimators_max_input, dialog.n_estimators_step_input, int),
                'max_depth': self._get_param_range(dialog.max_depth_min_input, dialog.max_depth_max_input, dialog.max_depth_step_input, int),
                'learning_rate': self._get_param_range(dialog.learning_rate_min_input, dialog.learning_rate_max_input, dialog.learning_rate_step_input, float),
                'gamma': self._get_param_range(dialog.gamma_min_input, dialog.gamma_max_input, dialog.gamma_step_input, int),
                'reg_alpha': self._get_param_range(dialog.alpha_min_input, dialog.alpha_max_input, dialog.alpha_step_input, float),
                'reg_lambda': self._get_param_range(dialog.lambda_min_input, dialog.lambda_max_input, dialog.lambda_step_input, float),
            }




            if dialog.device_input.text():
                if dialog.device_input.text().lower() not in ['cpu', 'gpu']:
                    QMessageBox.warning(self, 'Error', "Invalid device. Use 'cpu' or 'gpu'.")
                    return
                else:
                    param_grid['device'] = [dialog.device_input.text().lower()]
            else:

                param_grid['device'] = ['cpu']



            if dialog.booster_input.text():
                boosters = [b.strip() for b in dialog.booster_input.text().split(',')]
                valid_boosters = ['gbtree', 'gblinear', 'dart']
                for booster in boosters:
                    if booster.lower() not in valid_boosters:
                        QMessageBox.warning(self, 'Error', "Invalid booster. Use 'gbtree', 'gblinear', or 'dart'.")
                        return
                else:
                    param_grid['booster'] = [b.lower() for b in boosters]
            else:

                param_grid['booster'] = ['gbtree']


            if param_grid['n_estimators'] is None:
                param_grid['n_estimators'] = [1]
            if param_grid['max_depth'] is None:
                param_grid['max_depth'] = [6]
            if param_grid['learning_rate'] is None:
                param_grid['learning_rate'] = [0.3]
            if param_grid['gamma'] is None:
                param_grid['gamma'] = [0]
            if param_grid['reg_alpha'] is None:
                param_grid['reg_alpha'] = [0]
            if param_grid['reg_lambda'] is None:
                param_grid['reg_lambda'] = [1]

            if self.X_train_scaled is not None and self.X_test_scaled is not None:

                model = XGBRegressor()

                grid_search = GridSearchCV(estimator=model,param_grid=param_grid, cv=5,
                                           scoring='neg_mean_squared_error',
                                           error_score='raise')
                grid_search.fit(self.X_train_scaled, self.y_train)

                best_params = grid_search.best_params_
                best_score = grid_search.best_score_

                result_dialog = QMessageBox(self)
                result_dialog.setWindowTitle('Best XGBoost Hyperparameters')
                result_dialog.setText(f'Best hyperparameters (omitted settings use defaults): {best_params}\nBest score (negative mean squared error): {best_score}')
                result_dialog.exec_()

                self.plot_hyperparameter_graphs(grid_search.cv_results_)
            else:
                QMessageBox.warning(self, 'Error', 'Standardize the data first.')

    def plot_train_test_points(self):
        if self.X_train is not None and self.X_test is not None:

            self.axes.scatter(self.X_train.iloc[:, 0], self.X_train.iloc[:, 1], c='red', label='Training Set', s = 0.5)

            self.axes.scatter(self.X_test.iloc[:, 0], self.X_test.iloc[:, 1], c='blue', label='Test Set', s = 0.5)
            self.axes.legend()
            self.canvas.draw()
        else:
            QMessageBox.warning(self, 'Error', 'Split the data into training and test sets first.')

    def plot_hyperparameter_graphs(self, cv_results):
        for param_name in ['param_n_estimators', 'param_max_depth', 'param_learning_rate', 'param_gamma', 'param_reg_alpha', 'param_reg_lambda']:
            param_values = cv_results[param_name]
            mean_test_scores = cv_results['mean_test_score']
            graph_dialog = GraphDialog(self, param_name, param_values, mean_test_scores)
            graph_dialog.exec_()

    def fit_predict_xgboost_dialog(self):
        dialog = FitPredictXGBoostDialog(self)
        if dialog.exec_():
            params = {
                'n_estimators': int(dialog.n_estimators_input.text()) if dialog.n_estimators_input.text() else 1,
                'learning_rate': float(dialog.learning_rate_input.text()) if dialog.learning_rate_input.text() else 0.3,
                'max_depth': int(dialog.max_depth_input.text()) if dialog.max_depth_input.text() else 6,
                'gamma': float(dialog.gamma_input.text()) if dialog.gamma_input.text() else 0,
                'reg_alpha': float(dialog.reg_alpha_input.text()) if dialog.reg_alpha_input.text() else 0,
                'reg_lambda': float(dialog.reg_lambda_input.text()) if dialog.reg_lambda_input.text() else 1,
                'device': 'cpu',
                'booster': 'gbtree',
            }

            if dialog.device_input.text():
                if dialog.device_input.text().lower() not in ['cpu', 'gpu']:
                    QMessageBox.warning(self, 'Error', "Invalid device. Use 'cpu' or 'gpu'.")
                    return
                else:
                    params['device'] = 'cuda' if dialog.device_input.text().lower() == 'gpu' else 'cpu'


            if dialog.booster_input.text():
                    if dialog.booster_input.text().lower() not in ['gbtree', 'gblinear', 'dart']:
                        QMessageBox.warning(self, 'Error', "Invalid booster. Use 'gbtree', 'gblinear', or 'dart'.")
                        return
                    else:
                        params['booster'] = dialog.booster_input.text().lower()
            if self.X_train_scaled is not None and self.X_test_scaled is not None:

                model = XGBRegressor(**params)

                model.fit(self.X_train_scaled, self.y_train)

                y_pred = model.predict(self.X_test_scaled)
                result_dialog = QMessageBox(self)
                result_dialog.setWindowTitle('Prediction Results')
                result_dialog.setText(f'Predictions: {y_pred}')
                result_dialog.exec_()
            else:
                QMessageBox.warning(self, 'Error', 'Standardize the data first.')

    def on_press(self, event):
        if event.button == 1:
            if event.xdata is not None and event.ydata is not None:
                self.start_point = QPoint(int(event.xdata), int(event.ydata))
                self.rect = QRect(self.start_point, self.start_point)
                self.rect_patch = plt.Rectangle((self.rect.left(), self.rect.top()), self.rect.width(), self.rect.height(),
                                              fill=False, edgecolor='black', linewidth=1)
                self.axes.add_patch(self.rect_patch)
                self.canvas.draw()

    def on_motion(self, event):
        if event.button == 1 and self.start_point is not None:
            if event.xdata is not None and event.ydata is not None:
                self.rect.setBottomRight(QPoint(int(event.xdata), int(event.ydata)))
                self.rect_patch.set_xy((self.rect.left(), self.rect.top()))
                self.rect_patch.set_width(self.rect.width())
                self.rect_patch.set_height(self.rect.height())
                self.canvas.draw()

    def on_release(self, event):
        if event.button == 1 and self.start_point is not None and self.rect is not None:
            self.rect_patch.remove()
            self.canvas.draw()

            x0 = self.rect.topLeft().x()
            y0 = self.rect.topLeft().y()
            x1 = self.rect.bottomRight().x()
            y1 = self.rect.bottomRight().y()

            self.axes.set_xlim(x0, x1)
            self.axes.set_ylim(y1, y0)
            self.canvas.draw()
            self.start_point = None
            self.rect = None
            self.rect_patch = None

    def reset_zoom(self):
        self.figure.clear()
        if self.zmap_file_list.currentItem() is not None:
            self.visualize_zmap_file(self.zmap_file_list.currentItem())


# In[4]:


class ColumnSelectionDialog(QDialog):
    def __init__(self, column_names):
        super().__init__()
        self.setWindowTitle('Select a Column to Plot')
        self.selected_column = None
        layout = QVBoxLayout()

        self.column_list = QListWidget()
        for name in column_names:
            item = QListWidgetItem(name)
            self.column_list.addItem(item)
        layout.addWidget(self.column_list)

        ok_button = QPushButton("OK")
        ok_button.clicked.connect(self.accept)
        layout.addWidget(ok_button)
        self.setLayout(layout)

        self.column_list.itemClicked.connect(self.select_column)

    def select_column(self, item):
        self.selected_column = item.text()


# In[5]:


class ColumnSelectionDialogZmap(QDialog):
    def __init__(self, file_paths, canvas, figure):
        super().__init__()
        self.setWindowTitle('Select a ZMAP Grid')

        self.file_paths = file_paths
        self.file_list = QListWidget()
        self.file_list.addItems(self.file_paths)
        self.file_list.itemClicked.connect(self.visualize_zmap_file)

        layout = QVBoxLayout()
        layout.addWidget(self.file_list)
        self.setLayout(layout)

        self.canvas = canvas
        self.figure = figure

    def visualize_zmap_file(self, item):
        file_path = item.text()
        z_obj = ZMAPGrid(file_path)
        self.figure.clear()
        self.axes = self.figure.add_subplot(111)
        plot = z_obj.plot(cmap=self.cmap, vmin=self.vmin, vmax=self.vmax)

        self.figure.colorbar(plot, ax = self.axes)
        self.canvas.draw()
        plt.tight_layout()


# In[6]:


class DataVisualizationDialog(QDialog):
    def __init__(self, gdf, column_names):
        super().__init__()

        self.setWindowTitle(f'Plot: {column_names}')
        self.gdf = gdf
        self.column_names = column_names
        self.vmin = None
        self.vmax = None
        self.cmap = 'viridis'
        self.norm = mpl.colors.Normalize(vmin=self.vmin, vmax=self.vmax)
        self.markersize = 3
        self.profile_points = []


        self.figure = Figure()

        self.figure, self.axes = plt.subplots(figsize=(13,3), ncols = 1)
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        layout = QVBoxLayout()
        layout.addWidget(self.canvas)


        self.polygon = PolygonSelector(self.axes, self.onselect, useblit=True)
        self.plot_data(self.vmin, self.vmax, self.cmap, self.norm, self.markersize, self.axes)



        self.vmin_input = QLineEdit()
        self.vmin_input.setPlaceholderText("vmin")
        layout.addWidget(self.vmin_input)

        self.vmax_input = QLineEdit()
        self.vmax_input.setPlaceholderText("vmax")
        layout.addWidget(self.vmax_input)

        self.cmap_combo = QComboBox()
        self.cmap_combo.addItems(["viridis", "plasma", "magma", "inferno", "cividis"])
        layout.addWidget(self.cmap_combo)

        self.markersize_input = QLineEdit()
        self.markersize_input.setPlaceholderText("markersize")
        layout.addWidget(self.markersize_input)

        update_button = QPushButton('Update Plot')
        update_button.clicked.connect(self.update_plot)
        layout.addWidget(update_button)
        self.setLayout(layout)

        self.colorbar = None

    def plot_data(self, vmin, vmax, cmap, norm, markersize, axes):
        axes.clear()
        plot = self.gdf.plot(ax=axes, column=self.column_names, cmap=cmap, legend=False, vmin=vmin, vmax=vmax, markersize=markersize)
        self.scalar_mappable = cm.ScalarMappable(cmap=self.cmap, norm = self.norm)
        cax = self.axes.inset_axes([1.03, 0, 0.1, 1], transform = self.axes.transAxes)
        self.colorbar = self.figure.colorbar(self.scalar_mappable, ax = axes, cax=cax)
        axes.set_title(f'Plot: {self.column_names}')

    def update_plot(self):
        try:
            vmin = float(self.vmin_input.text()) if self.vmin_input.text() else None
            vmax = float(self.vmax_input.text()) if self.vmax_input.text() else None
            markersize = int(self.markersize_input.text()) if self.markersize_input.text() else 3
            norm = mpl.colors.Normalize(vmin=vmin, vmax=vmax)
            cmap = self.cmap_combo.currentText()
            cmap = mpl.colormaps[cmap]
        except ValueError:
            print('Invalid input')
            return

        self.vmin = vmin
        self.vmax = vmax
        self.cmap = cmap
        self.markersize = markersize
        self.norm = norm

        if self.colorbar:
            self.colorbar.remove()
        self.plot_data(self.vmin, self.vmax, self.cmap, self.norm, self.markersize, self.axes)
        self.canvas.draw()

    def onselect(self, verts, event):
        if event.button == 0:
            self.profile_points.append(verts[-1])
        elif event.button == 2:
            if len(self.profile_points) > 0:
                self.profile_points.append(verts[-1])
                self.build_profile_plot()

    def build_profile_plot(self):

        if len(self.profile_points) >= 2:

            values = self.gdf[self.column_names].values


            profile_dialog = ProfileDialog(self.profile_points, values)
            profile_dialog.exec_()


# In[7]:


class ProfileDialog(QDialog):
    def __init__(self, profile_points, values):
        super().__init__()
        self.setWindowTitle('Profile')


        self.figure = Figure()
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)


        self.axes = self.figure.add_subplot(111)


        self.plot_profile(profile_points, values)


        layout = QVBoxLayout()
        layout.addWidget(self.canvas)
        self.setLayout(layout)

    def plot_profile(self, profile_points, values):

        x_coords = [point[0] for point in profile_points]
        y_coords = [point[1] for point in profile_points]


        self.axes.plot(x_coords, values)


        self.axes.set_title(f'Profile for {self.column_name}')
        self.axes.set_xlabel("X")
        self.axes.set_ylabel(self.column_name)

        self.canvas.draw()


# In[8]:


class StatsVisualizationDialog(QDialog):
    def __init__(self, data):
        super().__init__()
        self.setWindowTitle('Descriptive Statistics')


        self.table = QTableWidget()
        self.table.setColumnCount(len(data.columns))
        self.table.setRowCount(len(data.columns) + 1)


        header_items = ['Column', 'Mean', 'Standard Deviation', 'Minimum', 'Maximum', '25th Percentile', '75th Percentile']
        for i, item in enumerate(header_items):
            self.table.setItem(0, i, QTableWidgetItem(item))


        for i, column in enumerate(data.columns):
            self.table.setItem(i + 1, 0, QTableWidgetItem(column))
            self.table.setItem(i + 1, 1, QTableWidgetItem(f"{data[column].mean():.2f}"))
            self.table.setItem(i + 1, 2, QTableWidgetItem(f"{data[column].std():.2f}"))
            self.table.setItem(i + 1, 3, QTableWidgetItem(f"{data[column].min():.2f}"))
            self.table.setItem(i + 1, 4, QTableWidgetItem(f"{data[column].max():.2f}"))
            self.table.setItem(i + 1, 5, QTableWidgetItem(f"{data[column].quantile(0.25):.2f}"))
            self.table.setItem(i + 1, 6, QTableWidgetItem(f"{data[column].quantile(0.75):.2f}"))

        self.table.resizeColumnsToContents()

        self.table.horizontalHeader().setStretchLastSection(True)


        layout = QVBoxLayout()
        layout.addWidget(self.table)
        self.setLayout(layout)


# In[9]:


class DataViewerDialog(QDialog):
    def __init__(self, data):
        super().__init__()
        self.setWindowTitle('View Data')
        self.table = QTableWidget()
        self.table.setColumnCount(len(data.columns))
        self.table.setRowCount(len(data.index))
        self.table.setHorizontalHeaderLabels(data.columns)
        for i, row in enumerate(data.values):
            for j, item in enumerate(row):
                self.table.setItem(i, j, QTableWidgetItem(str(item)))
        self.table.resizeColumnsToContents()
        layout = QVBoxLayout()
        layout.addWidget(self.table)
        self.setLayout(layout)


# In[10]:


class GraphDialog(QDialog):
    def __init__(self, parent, param_name, param_values, mean_test_scores):
        super().__init__(parent)
        self.setWindowTitle(f'Error vs. {param_name}')


        self.figure = Figure(figsize=(5, 4))
        self.canvas = FigureCanvas(self.figure)


        self.axes = self.figure.add_subplot(111)


        self.axes.plot(param_values, mean_test_scores, marker='o', linestyle='-')
        self.axes.set_xlabel(param_name)
        self.axes.set_ylabel('Error')
        self.axes.grid(True)


        layout = QVBoxLayout()
        layout.addWidget(self.canvas)
        self.setLayout(layout)


# In[11]:


class TrainTestSplitDialog(QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle('Train and Test')

        self.test_size_input = QLineEdit()
        self.test_size_input.setPlaceholderText('Test Share (0–100%)')

        self.ok_button = QPushButton('Apply')
        self.ok_button.clicked.connect(self.accept)

        layout = QVBoxLayout()
        layout.addWidget(QLabel('Enter the percentage reserved for testing:'))
        layout.addWidget(self.test_size_input)
        layout.addWidget(self.ok_button)
        self.setLayout(layout)


# In[12]:


class XGBoostDialog(QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle('Configure XGBoost Hyperparameters')


        self.n_estimators_label = QLabel('n_estimators\nNumber of trees. Enter a nonnegative integer.')
        self.n_estimators_min_input = QLineEdit()
        self.n_estimators_min_input.setPlaceholderText('Minimum')
        self.n_estimators_max_input = QLineEdit()
        self.n_estimators_max_input.setPlaceholderText('Maximum')
        self.n_estimators_step_input = QLineEdit()
        self.n_estimators_step_input.setPlaceholderText('Step')

        self.max_depth_label = QLabel('max_depth\nMaximum tree depth. Enter a nonnegative integer.')
        self.max_depth_min_input = QLineEdit()
        self.max_depth_min_input.setPlaceholderText('Minimum')
        self.max_depth_max_input = QLineEdit()
        self.max_depth_max_input.setPlaceholderText('Maximum')
        self.max_depth_step_input = QLineEdit()
        self.max_depth_step_input.setPlaceholderText('Step')

        self.learning_rate_label = QLabel('learning_rate\nBoosting step size. Enter a number from 0 to 1.')
        self.learning_rate_min_input = QLineEdit()
        self.learning_rate_min_input.setPlaceholderText('Minimum')
        self.learning_rate_max_input = QLineEdit()
        self.learning_rate_max_input.setPlaceholderText('Maximum')
        self.learning_rate_step_input = QLineEdit()
        self.learning_rate_step_input.setPlaceholderText('Step')

        self.device_label = QLabel('device\nChoose CPU or GPU. GPU training requires CUDA.')
        self.device_input = QLineEdit()
        self.device_input.setPlaceholderText("cpu or gpu")

        self.booster_label = QLabel('booster\nUse gbtree or dart for tree-based models, or gblinear for a linear model.')
        self.booster_input = QLineEdit()
        self.booster_input.setPlaceholderText('Booster types (lowercase, comma-separated)')

        self.gamma_label = QLabel('gamma\nMinimum loss reduction required for another split. Enter a nonnegative value.')
        self.gamma_min_input = QLineEdit()
        self.gamma_min_input.setPlaceholderText('Minimum')
        self.gamma_max_input = QLineEdit()
        self.gamma_max_input.setPlaceholderText('Maximum')
        self.gamma_step_input = QLineEdit()
        self.gamma_step_input.setPlaceholderText('Step')

        self.alpha_label = QLabel('reg_alpha\nL1 regularization on weights. Enter a nonnegative value.')
        self.alpha_min_input = QLineEdit()
        self.alpha_min_input.setPlaceholderText('Minimum')
        self.alpha_max_input = QLineEdit()
        self.alpha_max_input.setPlaceholderText('Maximum')
        self.alpha_step_input = QLineEdit()
        self.alpha_step_input.setPlaceholderText('Step')

        self.lambda_label = QLabel('reg_lambda\nL2 regularization on weights. Enter a nonnegative value.')
        self.lambda_min_input = QLineEdit()
        self.lambda_min_input.setPlaceholderText('Minimum')
        self.lambda_max_input = QLineEdit()
        self.lambda_max_input.setPlaceholderText('Maximum')
        self.lambda_step_input = QLineEdit()
        self.lambda_step_input.setPlaceholderText('Step')


        layout = QVBoxLayout()
        layout.addWidget(self.n_estimators_label)
        layout.addWidget(self.n_estimators_min_input)
        layout.addWidget(self.n_estimators_max_input)
        layout.addWidget(self.n_estimators_step_input)

        layout.addWidget(self.max_depth_label)
        layout.addWidget(self.max_depth_min_input)
        layout.addWidget(self.max_depth_max_input)
        layout.addWidget(self.max_depth_step_input)

        layout.addWidget(self.learning_rate_label)
        layout.addWidget(self.learning_rate_min_input)
        layout.addWidget(self.learning_rate_max_input)
        layout.addWidget(self.learning_rate_step_input)

        layout.addWidget(self.device_label)
        layout.addWidget(self.device_input)

        layout.addWidget(self.booster_label)
        layout.addWidget(self.booster_input)

        layout.addWidget(self.gamma_label)
        layout.addWidget(self.gamma_min_input)
        layout.addWidget(self.gamma_max_input)
        layout.addWidget(self.gamma_step_input)

        layout.addWidget(self.alpha_label)
        layout.addWidget(self.alpha_min_input)
        layout.addWidget(self.alpha_max_input)
        layout.addWidget(self.alpha_step_input)

        layout.addWidget(self.lambda_label)
        layout.addWidget(self.lambda_min_input)
        layout.addWidget(self.lambda_max_input)
        layout.addWidget(self.lambda_step_input)


        self.ok_button = QPushButton('Apply')
        self.ok_button.clicked.connect(self.accept)
        layout.addWidget(self.ok_button)

        self.setLayout(layout)


# In[13]:


class FitPredictXGBoostDialog(QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle('Choose Training Hyperparameters')


        self.n_estimators_label = QLabel('n_estimators\nNumber of trees. Enter a nonnegative integer.')
        self.n_estimators_input = QLineEdit()
        self.n_estimators_input.setPlaceholderText('Enter a Value')

        self.max_depth_label = QLabel('max_depth\nMaximum tree depth. Enter a nonnegative integer.')
        self.max_depth_input = QLineEdit()
        self.max_depth_input.setPlaceholderText('Enter a Value')

        self.learning_rate_label = QLabel('learning_rate\nBoosting step size. Enter a number from 0 to 1.')
        self.learning_rate_input = QLineEdit()
        self.learning_rate_input.setPlaceholderText('Enter a Value')

        self.device_label = QLabel('device\nChoose CPU or GPU. GPU training requires CUDA.')
        self.device_input = QLineEdit()
        self.device_input.setPlaceholderText("cpu or gpu")

        self.booster_label = QLabel('booster\nUse gbtree or dart for tree-based models, or gblinear for a linear model.')
        self.booster_input = QLineEdit()
        self.booster_input.setPlaceholderText('Booster types (lowercase, comma-separated)')

        self.gamma_label = QLabel('gamma\nMinimum loss reduction required for another split. Enter a nonnegative value.')
        self.gamma_input = QLineEdit()
        self.gamma_input.setPlaceholderText('Enter a Value')

        self.reg_alpha_label = QLabel('reg_alpha\nL1 regularization on weights. Enter a nonnegative value.')
        self.reg_alpha_input = QLineEdit()
        self.reg_alpha_input.setPlaceholderText('Enter a Value')

        self.reg_lambda_label = QLabel('reg_lambda\nL2 regularization on weights. Enter a nonnegative value.')
        self.reg_lambda_input = QLineEdit()
        self.reg_lambda_input.setPlaceholderText('Enter a Value')


        layout = QVBoxLayout()
        layout.addWidget(self.n_estimators_label)
        layout.addWidget(self.n_estimators_input)
        layout.addWidget(self.max_depth_label)
        layout.addWidget(self.max_depth_input)
        layout.addWidget(self.learning_rate_label)
        layout.addWidget(self.learning_rate_input)
        layout.addWidget(self.device_label)
        layout.addWidget(self.device_input)
        layout.addWidget(self.booster_label)
        layout.addWidget(self.booster_input)
        layout.addWidget(self.gamma_label)
        layout.addWidget(self.gamma_input)
        layout.addWidget(self.reg_alpha_label)
        layout.addWidget(self.reg_alpha_input)
        layout.addWidget(self.reg_lambda_label)
        layout.addWidget(self.reg_lambda_input)


        self.ok_button = QPushButton('Apply')
        self.ok_button.clicked.connect(self.accept)
        layout.addWidget(self.ok_button)

        self.setLayout(layout)


# In[14]:


if __name__ == '__main__':
    app = QApplication(sys.argv)
    viewer = GrdFileViewer()
    viewer.show()
    sys.exit(app.exec_())
