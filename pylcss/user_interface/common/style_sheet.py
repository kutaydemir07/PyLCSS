# Copyright (c) 2026 Kutay Demir.
# Licensed under the PolyForm Shield License 1.0.0. See LICENSE file for details.

"""The look of the whole program as one Qt style sheet.

A widget that looks different has an object name or a property such as ``tone="warning"`` that is
listed here (see :func:`theme_manager.set_look`). So it follows the theme by itself.
"""

from __future__ import annotations

from pathlib import Path

from .language import interface_fonts
from .theme_colors import FONT_FAMILIES, THEMES

_ICONS = Path(__file__).with_name("icons")


def application_style_sheet(theme: str) -> str:
    """The style sheet of ``theme``; the themes differ only in color."""
    colors = THEMES[theme]
    return _controls(colors, theme) + _window_frame(colors) + _pages(colors) + _viewer(colors)


def _controls(c: dict[str, str], theme: str) -> str:
    """Buttons, fields, lists and the other controls of Qt."""

    def icon(name: str) -> str:
        return f'url("{(_ICONS / name).as_posix()}.svg")'

    return f"""
QMainWindow, QDialog {{
    background-color: {c["bg_dark"]};
    color: {c["text_main"]};
}}
QWidget {{
    color: {c["text_main"]};
    font-family: {", ".join(f'"{family}"' for family in (*FONT_FAMILIES, *interface_fonts()))}, sans-serif;
    font-size: 9.5pt;
}}
QToolTip {{
    background-color: {c["bg_panel"]};
    color: {c["text_main"]};
    border: 1px solid {c["outline"]};
    padding: 5px 7px;
}}

QTabWidget::pane {{
    border: none;
    border-top: 1px solid {c["border"]};
    background-color: {c["bg_panel"]};
}}
QTabBar {{ background: transparent; }}
QTabBar::tab {{
    background-color: transparent;
    color: {c["text_dim"]};
    padding: 7px 4px;
    margin-right: 16px;
    border: none;
    border-bottom: 2px solid transparent;
}}
QTabBar::tab:selected {{
    color: {c["text_main"]};
    border-bottom: 2px solid {c["primary"]};
    font-weight: 600;
}}
QTabBar::tab:hover:!selected {{ color: {c["text_main"]}; }}
QTabBar::tab:disabled {{ color: {c["text_disabled"]}; }}

QPushButton {{
    background-color: {c["bg_panel"]};
    color: {c["text_main"]};
    border: 1px solid {c["outline"]};
    padding: 5px 12px;
    border-radius: 5px;
    font-weight: 500;
    min-width: 52px;
    min-height: 18px;
    text-align: center;
}}
QPushButton:hover {{ background-color: {c["bg_input"]}; }}
QPushButton:pressed {{ background-color: {c["selected"]}; }}
QPushButton:focus {{ border-color: {c["focus"]}; }}
QPushButton:disabled {{
    background-color: transparent;
    border-color: {c["border"]};
    color: {c["text_disabled"]};
}}
/* The one main action of a page or dialog. */
QPushButton[primary="true"], QDialog QPushButton:default {{
    background-color: {c["primary"]};
    border-color: {c["primary"]};
    color: {c["on_primary"]};
    font-weight: 600;
}}
QPushButton[primary="true"]:hover, QDialog QPushButton:default:hover {{
    background-color: {c["primary_hover"]};
    border-color: {c["primary_hover"]};
}}
QPushButton[primary="true"]:focus, QDialog QPushButton:default:focus {{
    border: 2px solid {c["focus"]};
    padding: 4px 11px;
}}
QPushButton[primary="true"]:disabled, QDialog QPushButton:default:disabled {{
    background-color: {c["selected"]};
    border-color: {c["selected"]};
    color: {c["text_dim"]};
}}
/* A button that stays down is filled only while it is on. */
QPushButton[checkable="true"]:checked {{
    background-color: {c["selected"]};
    border-color: {c["text_dim"]};
    font-weight: 600;
}}
QPushButton[checkable="true"]:checked:disabled {{
    background-color: {c["bg_input"]};
    border-color: {c["border"]};
    color: {c["text_disabled"]};
}}
QToolButton {{
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: 5px;
    padding: 4px;
}}
QToolButton:hover {{ background-color: {c["bg_input"]}; }}
QToolButton:pressed {{ background-color: {c["selected"]}; }}
QToolButton:focus {{ border-color: {c["focus"]}; }}
QToolButton:checked {{
    background-color: {c["selected"]};
    border-color: {c["selected"]};
}}
QToolButton:disabled {{ color: {c["text_disabled"]}; }}
QToolButton::menu-indicator {{ image: none; width: 0px; }}

QLabel {{ color: {c["text_main"]}; }}
QLabel[strong="true"] {{ font-weight: 600; }}
QLabel[tone="warning"] {{ color: {c["warn_text"]}; }}
QLabel[tone="bad"] {{ color: {c["danger"]}; }}
QLabel:disabled {{ color: {c["text_disabled"]}; }}

QCheckBox, QRadioButton {{ spacing: 7px; }}
QCheckBox:disabled, QRadioButton:disabled {{ color: {c["text_disabled"]}; }}
QCheckBox::indicator, QRadioButton::indicator, QGroupBox::indicator, QAbstractItemView::indicator {{
    width: 14px;
    height: 14px;
    border: 1px solid {c["outline"]};
    background-color: {c["bg_panel"]};
}}
QCheckBox::indicator, QGroupBox::indicator, QAbstractItemView::indicator {{ border-radius: 3px; }}
QRadioButton::indicator {{ border-radius: 8px; }}
QCheckBox::indicator:hover, QRadioButton::indicator:hover,
QGroupBox::indicator:hover, QAbstractItemView::indicator:hover {{ border-color: {c["text_main"]}; }}
QCheckBox:focus, QRadioButton:focus {{ outline: none; }}
QCheckBox::indicator:focus, QRadioButton::indicator:focus {{
    border-color: {c["focus"]};
}}
QCheckBox::indicator:checked, QGroupBox::indicator:checked, QAbstractItemView::indicator:checked {{
    background-color: {c["primary"]};
    border-color: {c["primary"]};
    image: {icon("check_" + theme)};
}}
QCheckBox::indicator:indeterminate {{ background-color: {c["outline"]}; }}
QRadioButton::indicator:checked {{
    width: 6px;
    height: 6px;
    border: 5px solid {c["primary"]};
}}
QCheckBox::indicator:disabled, QRadioButton::indicator:disabled,
QGroupBox::indicator:disabled, QAbstractItemView::indicator:disabled {{
    background-color: {c["bg_input"]};
    border-color: {c["text_disabled"]};
}}
QCheckBox::indicator:checked:disabled, QGroupBox::indicator:checked:disabled,
QAbstractItemView::indicator:checked:disabled {{ background-color: {c["text_disabled"]}; }}

QLineEdit, QTextEdit, QPlainTextEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
    background-color: {c["bg_panel"]};
    color: {c["text_main"]};
    border: 1px solid {c["outline"]};
    border-radius: 5px;
    padding: 4px 7px;
    min-height: 18px;
    selection-background-color: {c["selection"]};
    selection-color: {c["text_main"]};
}}
QLineEdit:focus, QTextEdit:focus, QPlainTextEdit:focus, QSpinBox:focus,
QDoubleSpinBox:focus, QComboBox:focus {{ border: 1px solid {c["focus"]}; }}
QLineEdit:disabled, QTextEdit:disabled, QPlainTextEdit:disabled,
QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled {{
    background-color: {c["bg_dark"]};
    color: {c["text_disabled"]};
    border-color: {c["border"]};
}}
/* A field whose last entry was changed or refused. */
QLineEdit[noticed="true"], QAbstractSpinBox[noticed="true"] {{ border-color: {c["warn_text"]}; }}
QSpinBox, QDoubleSpinBox {{ padding-right: 18px; }}
QSpinBox::up-button, QDoubleSpinBox::up-button {{
    subcontrol-origin: border;
    subcontrol-position: top right;
    width: 17px;
    border: none;
    background: transparent;
}}
QSpinBox::down-button, QDoubleSpinBox::down-button {{
    subcontrol-origin: border;
    subcontrol-position: bottom right;
    width: 17px;
    border: none;
    background: transparent;
}}
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{
    width: 9px;
    height: 9px;
    image: {icon("up_" + theme)};
}}
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{
    width: 9px;
    height: 9px;
    image: {icon("down_" + theme)};
}}
QSpinBox::up-arrow:disabled, QDoubleSpinBox::up-arrow:disabled,
QSpinBox::up-arrow:off, QDoubleSpinBox::up-arrow:off {{
    image: {icon("up_disabled")};
}}
QSpinBox::down-arrow:disabled, QDoubleSpinBox::down-arrow:disabled,
QSpinBox::down-arrow:off, QDoubleSpinBox::down-arrow:off {{
    image: {icon("down_disabled")};
}}
QComboBox::drop-down {{
    subcontrol-origin: padding;
    subcontrol-position: center right;
    width: 20px;
    border: none;
}}
QComboBox::down-arrow {{
    width: 11px;
    height: 11px;
    image: {icon("down_" + theme)};
}}
QPushButton::menu-indicator {{
    subcontrol-origin: padding;
    subcontrol-position: center right;
    right: 5px;
    width: 11px;
    height: 11px;
    image: {icon("down_" + theme)};
}}
#RunButton::menu-indicator {{ image: none; width: 0px; }}
QComboBox::down-arrow:disabled {{ image: {icon("down_disabled")}; }}
/* The list opens below its field, not on top of it. */
QComboBox {{ combobox-popup: 0; }}
QComboBox QAbstractItemView {{
    background-color: {c["bg_panel"]};
    color: {c["text_main"]};
    border: 1px solid {c["outline"]};
    padding: 3px;
    outline: none;
    selection-background-color: {c["selected"]};
    selection-color: {c["text_main"]};
}}
QComboBox QAbstractItemView::item {{ min-height: 24px; padding: 0 6px; }}
QMessageBox {{
    messagebox-question-icon: {icon("question_" + theme)};
    messagebox-information-icon: {icon("information_" + theme)};
    messagebox-warning-icon: {icon("warning_" + theme)};
    messagebox-critical-icon: {icon("critical_" + theme)};
}}

QMenuBar {{ background-color: {c["bg_panel"]}; }}
QMenuBar::item {{ background: transparent; padding: 5px 9px; border-radius: 4px; }}
QMenuBar::item:selected, QMenuBar::item:pressed {{ background: {c["bg_input"]}; }}
QMenu {{
    background-color: {c["bg_panel"]};
    color: {c["text_main"]};
    border: 1px solid {c["outline"]};
    border-radius: 6px;
    padding: 5px;
}}
QMenu::item {{
    padding: 6px 22px 6px 10px;
    border-radius: 4px;
    background: transparent;
}}
QMenu::icon {{ padding-left: 8px; }}
QMenu::item:selected {{ background-color: {c["bg_input"]}; }}
QMenu::item:disabled {{ color: {c["text_disabled"]}; background: transparent; }}
QMenu::separator {{ height: 1px; background: {c["border"]}; margin: 5px 6px; }}

QListView, QTreeView, QTableView {{
    background-color: {c["bg_panel"]};
    alternate-background-color: {c["bg_dark"]};
    color: {c["text_main"]};
    outline: none;
    selection-background-color: {c["selected"]};
    selection-color: {c["text_main"]};
}}
QTableView, QTableWidget {{
    background-color: {c["bg_panel"]};
    gridline-color: {c["border"]};
    border: none;
}}
QTableWidget::item {{ padding: 5px; }}
QListView::item:hover, QTreeView::item:hover {{ background-color: {c["bg_input"]}; }}
QTableView::item:selected, QTableWidget::item:selected,
QListView::item:selected, QTreeView::item:selected {{
    background-color: {c["selected"]};
    color: {c["text_main"]};
}}
QHeaderView {{ background-color: {c["bg_panel"]}; }}
QHeaderView::section {{
    background-color: {c["bg_panel"]};
    color: {c["text_dim"]};
    padding: 6px 5px;
    border: none;
    border-bottom: 1px solid {c["border"]};
    font-weight: 600;
}}
QScrollBar:vertical {{
    background: transparent;
    width: 10px;
    margin: 0px;
}}
QScrollBar:horizontal {{
    background: transparent;
    height: 10px;
    margin: 0px;
}}
QScrollBar::handle:vertical {{
    background: {c["outline"]};
    min-height: 28px;
    border-radius: 3px;
    margin: 2px;
}}
QScrollBar::handle:horizontal {{
    background: {c["outline"]};
    min-width: 28px;
    border-radius: 3px;
    margin: 2px;
}}
QScrollBar::handle:hover {{ background: {c["text_dim"]}; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0px; }}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ width: 0px; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
QAbstractScrollArea::corner {{ background: transparent; }}
QGroupBox {{
    border: none;
    border-top: 1px solid {c["border"]};
    margin-top: 22px;
    padding-top: 6px;
    font-weight: 600;
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    subcontrol-position: top left;
    padding: 0;
    left: 0;
    color: {c["text_main"]};
}}
QProgressBar {{
    background-color: {c["selected"]};
    border: none;
    border-radius: 2px;
    max-height: 4px;
    text-align: center;
    color: transparent;
}}
QProgressBar::chunk {{ background-color: {c["focus"]}; border-radius: 2px; }}
QSlider::groove:horizontal {{
    height: 4px;
    background: {c["selected"]};
    border-radius: 2px;
}}
QSlider::handle:horizontal {{
    width: 14px;
    height: 14px;
    margin: -5px 0;
    border-radius: 7px;
    background: {c["primary"]};
}}
QSlider::handle:horizontal:focus {{ background: {c["focus"]}; }}
QSplitter::handle {{ background-color: {c["border"]}; }}
QSplitter::handle:horizontal {{ width: 1px; }}
QSplitter::handle:vertical {{ height: 1px; }}
QSplitter::handle:hover {{ background-color: {c["focus"]}; }}
QStatusBar {{
    background-color: {c["bg_panel"]};
    color: {c["text_dim"]};
    border-top: 1px solid {c["border"]};
}}
QStatusBar::item {{ border: none; }}
QStatusBar QLabel {{ color: {c["text_dim"]}; }}
"""


def _window_frame(c: dict[str, str]) -> str:
    """The rail, the bar at the top, the steps and the settings around a page."""
    return f"""
#Rail {{ background-color: {c["bg_panel"]}; border-right: 1px solid {c["border"]}; }}
#Rail QToolButton {{
    color: {c["text_soft"]};
    border-radius: 6px;
    padding: 6px 2px 5px 2px;
    font-size: 8.5pt;
}}
#Rail QToolButton::menu-indicator {{ image: none; }}
#Rail QToolButton:checked {{ color: {c["text_main"]}; font-weight: 600; }}
#Rail QToolButton:disabled {{ color: {c["text_disabled"]}; }}
#TopBar {{ background-color: {c["bg_panel"]}; border-bottom: 1px solid {c["border"]}; }}
#SearchButton {{ min-height: 28px; max-height: 28px; padding: 0; }}
#TopBarProgress {{ color: {c["text_soft"]}; }}
#RunButton {{ min-width: 0; padding: 5px 16px; }}
#ProjectChip, #AttentionChip {{ min-width: 0; }}
#AttentionChip {{
    background-color: {c["warn_bg"]};
    border: 1px solid {c["warn_bg"]};
    color: {c["warn_text"]};
    font-weight: 600;
}}
#ProjectChip {{
    background: transparent;
    border: 1px solid transparent;
    color: {c["text_dim"]};
    padding: 3px 8px;
}}
#ProjectChip[state="unsaved"] {{ color: {c["text_main"]}; }}
#ProjectChip:hover {{ background-color: {c["bg_input"]}; }}
#ProjectChip:focus {{ border-color: {c["focus"]}; }}
#SavedList {{
    background-color: {c["bg_panel"]}; border: 1px solid {c["outline"]};
}}
#AttentionChip:hover {{ border-color: {c["warn_text"]}; }}
#AttentionChip:focus {{ border-color: {c["focus"]}; }}
#StepsPanel, #SettingsPanel, #SettingsFooter {{ background-color: {c["bg_panel"]}; }}
#StepList {{ background-color: {c["bg_panel"]}; border: none; }}
#StepList::item, #StepList::item:hover, #StepList::item:selected {{ background: transparent; }}
#SettingsPanel QScrollArea, #SettingsPanel QScrollArea > QWidget > QWidget,
#ResultTables QScrollArea, #ResultTables QScrollArea > QWidget > QWidget {{
    background-color: {c["bg_panel"]};
    border: none;
}}
#SettingsFooter {{ border-top: 1px solid {c["border"]}; }}
#NextStep {{ text-align: left; padding-left: 12px; }}
#WorkArea {{ background-color: {c["canvas"]}; }}
"""


def _pages(c: dict[str, str]) -> str:
    """Labels, cards and buttons with a name of their own."""
    return f"""
#ToolRow {{
    background-color: {c["bg_panel"]}; border: 1px solid {c["border"]}; border-radius: 6px;
}}
#ToolRow QToolButton {{ padding: 4px 8px; font-weight: 600; }}
#GroupTitle {{ font-weight: 600; }}
#EmptyState {{ color: {c["text_soft"]}; background: transparent; font-size: 14px; padding: 24px; }}
#PlotArea, #PlotArea > QWidget, #PlotArea > QWidget > QWidget {{ background: transparent; }}
#LinkButton {{
    border: none; background: transparent; padding: 0; min-width: 0; text-align: left;
    color: {c["text_soft"]}; text-decoration: underline;
}}
#LinkButton:hover {{ color: {c["text_main"]}; }}
#LinkButton:disabled {{ color: {c["text_disabled"]}; }}
#PlotCard #ChartLegend {{ background: transparent; color: {c["chart_fg"]}; border: none; }}
#PlotCard {{
    background-color: {c["chart_bg"]}; border: 1px solid {c["border"]}; border-radius: 4px;
}}
QDialogButtonBox {{ dialogbuttonbox-buttons-have-icons: 0; }}
/* Without a width of its own a button is never narrower than its text. */
QDialogButtonBox QPushButton {{ min-width: 0; padding: 5px 18px; }}
#PlotCard #GroupTitle {{ color: {c["chart_fg"]}; }}
#PanelToggle {{ color: {c["text_soft"]}; padding: 1px 6px; }}
#PanelToggle:hover {{ color: {c["text_main"]}; }}
#picking_toolbar {{
    background-color: {c["bg_panel"]};
    border-bottom: 2px solid {c["focus"]};
}}
#PickTitle {{ font-weight: 600; }}
#PageTitle {{ font-size: 11.5pt; font-weight: 600; }}
#Outcome {{ font-size: 11.5pt; font-weight: 600; }}
#EntryNotice {{ color: {c["warn_text"]}; }}
#PageSubtitle, #FieldHint {{ color: {c["text_dim"]}; }}
#Notice {{
    background-color: {c["warn_bg"]};
    color: {c["warn_text"]};
    border-radius: 6px;
    padding: 9px 11px;
}}
#UpdateRow {{ background-color: {c["bg_panel"]}; border-bottom: 1px solid {c["border"]}; }}
#StartTitle {{ font-size: 16pt; font-weight: 600; }}
#TwoLineButton {{ text-align: left; padding: 0; }}
#StartPanel #TwoLineButton {{ background: transparent; border-color: transparent; }}
#StartPanel #TwoLineButton:hover {{ background-color: {c["bg_panel"]}; border-color: {c["border"]}; }}
#StartPanel #TwoLineButton:focus {{ border-color: {c["focus"]}; }}
#ProjectCard {{
    text-align: left; padding: 0;
    background-color: {c["bg_panel"]}; border: 1px solid {c["border"]}; border-radius: 4px;
}}
#ProjectCard:hover, #ProjectCard:focus {{ border-color: {c["focus"]}; }}
#ProjectPicture {{ background-color: {c["canvas"]}; }}
#ButtonTitle {{ font-weight: 600; }}
#SectionHeader {{
    background: transparent;
    border: none;
    border-top: 1px solid {c["border"]};
    border-radius: 0;
    padding: 9px 2px 7px 2px;
    text-align: left;
    font-weight: 600;
}}
#SectionHeader:hover {{ color: {c["text_main"]}; background-color: {c["bg_input"]}; }}
#SectionHeader:focus {{ border: 1px solid {c["focus"]}; }}
#ExampleList {{ border: none; }}
#ExampleList::item {{ padding: 6px 8px; }}
#ExampleDetails {{ border: none; background: transparent; padding: 0; }}
#GuidePage {{ border: none; border-radius: 0; padding: 0; }}
#ResultHighlightValue {{ font-size: 19pt; font-weight: 600; }}
#ResultTables {{ background-color: {c["bg_panel"]}; }}
#CommandPalette {{
    background-color: {c["bg_panel"]};
    border: 1px solid {c["outline"]};
}}
#PaletteField {{
    border: none;
    border-bottom: 1px solid {c["border"]};
    border-radius: 0;
    padding: 11px 17px;
    font-size: 11pt;
}}
#PaletteList {{ border: none; padding: 5px 0; }}
#PaletteList::item, #PaletteList::item:selected {{ background: transparent; }}
#PaletteEmpty {{ color: {c["text_dim"]}; padding: 24px; }}
#ResultsPanel, #helpSidebar {{ background-color: {c["bg_panel"]}; }}
#helpSidebar {{ border-right: 1px solid {c["border"]}; }}
#helpSidebar QTreeWidget {{ border: none; }}
#helpSidebar QTreeWidget::item {{ padding: 5px 7px; }}
#CodeField {{
    border-color: {c["border"]};
    font-family: Consolas, "DejaVu Sans Mono", monospace;
    font-size: 10pt;
}}
/* Joined buttons of which one is chosen. */
#Segment {{ min-width: 0; padding: 5px 4px; border-radius: 0; }}
#Segment[place="left"] {{ border-top-left-radius: 4px; border-bottom-left-radius: 4px; }}
#Segment[place="right"] {{ border-top-right-radius: 4px; border-bottom-right-radius: 4px; }}
#Segment[joined="true"] {{ border-left-width: 0; }}
#Segment:checked {{
    background-color: {c["primary"]}; border-color: {c["primary"]}; color: {c["on_primary"]};
}}
#Segment:checked:disabled {{
    background-color: {c["selected"]}; border-color: {c["border"]}; color: {c["text_dim"]};
}}
"""


def _viewer(c: dict[str, str]) -> str:
    """The bars on the 3D view."""
    return f"""
#result_bar, #view_toolbar, #playback_bar {{ background: {c["canvas"]}; }}
#view_tools, #playback_card {{
    background: {c["bg_panel"]}; border: 1px solid {c["border"]}; border-radius: 7px;
}}
#view_tools QToolButton {{ padding: 4px 10px; font-weight: 600; }}
#playback_card QToolButton {{ padding: 4px 5px; font-weight: 600; }}
#playback_card QSlider::sub-page:horizontal {{ background: {c["text_dim"]}; border-radius: 2px; }}
#playback_end {{ color: {c["text_dim"]}; }}
"""
