import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import logging
import argparse
import seaborn as sns
import yaml
from sklearn.preprocessing import LabelEncoder
from jinja2 import Environment, FileSystemLoader
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import os
from scipy.stats import pearsonr

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('data_analys.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

env = Environment(loader=FileSystemLoader('.'))
template = env.get_template('template1.html')

def load_name(file_name):
    try:
        try:
            return pd.read_csv(file_name, encoding='utf-8')
        except UnicodeDecodeError:
            return pd.read_csv(file_name, encoding='cp1251')
    except Exception as e:
        logger.error(f"Ошибка загрузки файла {str(e)}")
        raise

def infocars(cars_df):
    logger.info(f"Информация о количестве строк в dataset {cars_df.shape}")
    logger.info(f"Информация о количестве колонок в dataset {len(cars_df.columns)}")
    logger.info(f"Информация о типах данных колонок dataset {cars_df.dtypes}")
    logger.info(f"Статичстическая информация о dataset {cars_df.describe()}")
    logger.info(f"Пропущенные значения: \n{cars_df.isnull().sum()}")
    logger.info(f"Дубликаты: {cars_df.duplicated().sum()}")
    num_col = cars_df.select_dtypes(include=['number'])
    logger.info(f"Информация о количестве численных столбцов {len(num_col.columns)}")
    logger.info(f"Информация о количестве категориальных столбцов {len(cars_df.select_dtypes(include=['object']).columns)}")

def temphtml(cars_df, template, plots=None, output_dir=None):
    if plots is None:
        plots = {}
    html_plots = {}
    html_dir = os.path.dirname(os.path.abspath('cars.html'))
    
    for plot_name, plot_path in plots.items():
        if plot_path and os.path.exists(plot_path):
            html_plots[plot_name] = os.path.relpath(plot_path, start=html_dir)
        else:
            html_plots[plot_name] = None
    
    html = template.render(
        title="Cars_dataset_2025",
        date=datetime.now().strftime("%Y-%m-%d %H:%M"),
        table=cars_df.to_html(index=False, classes='my-table'),
        font_family="Arial,sans-serif",
        plots=html_plots
    )
    
    with open('cars.html', 'w', encoding='utf-8') as f:
        f.write(html)

def generate_plots(cars_df, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    plots = {}
    plots['heatmap'] = generate_heatmap(cars_df, output_dir)
    plots['histogram'] = generate_histogram(cars_df, output_dir)
    plots['boxplot'] = generate_boxplot(cars_df, output_dir)
    plots['violinplot'] = generate_violinplot(cars_df, output_dir)
    plots['histogram_plotly'] = generate_plotly_histogram(cars_df,output_dir)
    plots['scatter_plotly'] = generate_scatterplot(cars_df,output_dir)
    plots['pie_plotly'] = generate_pie(cars_df,output_dir)
    plots['dddscatter_plotly'] = generate_3d_scatter(cars_df,output_dir)
    plots['animation_plotly'] = generate_animated_scatter(cars_df,output_dir)
    plots['table_plotly'] = generate_table(cars_df,output_dir)
    plots['lineddd_plotly'] = generate_3d_line(cars_df,output_dir)
    plots['sunburst_plotly'] = generate_sunburst(cars_df,output_dir)
    plots['parallel_plotly'] = generate_parallel(cars_df,output_dir)
    plots['treemap_plotly'] = generate_treemap(cars_df,output_dir)
    plots['correlation_matrix'] = calculate_correlation_matrix(cars_df,output_dir)
    # plots['tube_plotly'] = generate_tube(output_dir)
    return plots

def generate_heatmap(cars_df, output_dir):
    try:
        cars_df_cat = cars_df.select_dtypes(include=['object']).copy()
        le = LabelEncoder()
        for col in cars_df_cat.columns:
            cars_df_cat[col] = le.fit_transform(cars_df_cat[col])
        plt.figure(figsize=(40, 40))
        sns.heatmap(cars_df_cat.corr(), annot=True, cbar=True, cmap='Blues', fmt='.2f')
        plot_path = os.path.join(output_dir, 'heatmap.png')
        plt.savefig(plot_path, bbox_inches='tight', dpi=300)
        plt.close()
        return plot_path
    except Exception as e:
        logger.error(f"Ошибка при построении тепловой карты {str(e)}")
        return None

def generate_histogram(cars_df, output_dir):
    try:
        cars_df_cat = cars_df.select_dtypes(include=['object']).copy()
        le = LabelEncoder()
        for col in cars_df_cat.columns:
            cars_df_cat[col] = le.fit_transform(cars_df_cat[col])
        fig, axes = plt.subplots(2, 6, figsize=(40, 40))
        axes_flatten = axes.flatten()
        for i, col in enumerate(cars_df_cat.columns):
            sns.histplot(data=cars_df_cat, x=col, kde=True, bins=30, ax=axes_flatten[i])
            axes_flatten[i].set_title(f'{col}')
            axes_flatten[i].set_xlabel('')
            axes_flatten[i].grid(True, axis='y', linestyle='--', alpha=0.7)
            axes_flatten[i].tick_params(axis='x', rotation=45)
        for j in range(i + 1, len(axes_flatten)):
            axes_flatten[j].axis('off')
        plot_path = os.path.join(output_dir, 'histogram.png')
        plt.savefig(plot_path, bbox_inches='tight', dpi=300)
        plt.close()
        return plot_path
    except Exception as e:
        logger.error(f"Ошибка при построении гистограммы {str(e)}")
        return None

def generate_boxplot(cars_df, output_dir):
    try:
        cars_df_cat = cars_df.select_dtypes(include=['object']).copy()
        le = LabelEncoder()
        for col in cars_df_cat.columns:
            cars_df_cat[col] = le.fit_transform(cars_df_cat[col])
        fig, axes = plt.subplots(2, 6, figsize=(40, 40))
        axes_flatten = axes.flatten()
        for i, col in enumerate(cars_df_cat.columns):
            sns.boxplot(data=cars_df_cat, x=col, ax=axes_flatten[i])
            axes_flatten[i].set_title(f'{col}')
            axes_flatten[i].set_xlabel('')
            axes_flatten[i].tick_params(axis='x', rotation=45)
        for j in range(i + 1, len(axes_flatten)):
            axes_flatten[j].axis('off')
        plot_path = os.path.join(output_dir, 'boxplot.png')
        plt.savefig(plot_path, bbox_inches='tight', dpi=300)
        plt.close()
        return plot_path
    except Exception as e:
        logger.error(f"Ошибка при построении боксплотов {str(e)}")
        return None

def generate_violinplot(cars_df, output_dir):
    try:
        cars_df_cat = cars_df.select_dtypes(include=['object']).copy()
        le = LabelEncoder()
        for col in cars_df_cat.columns:
            cars_df_cat[col] = le.fit_transform(cars_df_cat[col])
        fig, axes = plt.subplots(2, 6, figsize=(40, 40))
        axes_flatten = axes.flatten()
        for i, col in enumerate(cars_df_cat.columns):
            sns.violinplot(data=cars_df_cat, x=col, ax=axes_flatten[i])
            axes_flatten[i].set_title(f'{col}')
            axes_flatten[i].set_xlabel('')
            axes_flatten[i].tick_params(axis='x', rotation=45)
        for j in range(i + 1, len(axes_flatten)):
            axes_flatten[j].axis('off')
        plot_path = os.path.join(output_dir, 'violinplot.png')
        plt.savefig(plot_path, bbox_inches='tight', dpi=300)
        plt.close()
        return plot_path
    except Exception as e:
        logger.error(f"Ошибка при построении скрипичных графиков {str(e)}")
        return None
    
def generate_plotly_histogram(cars_df,output_dir):
    try:
        cars_df_cat = cars_df.select_dtypes(include=['object'])
        le = LabelEncoder()
        for col in cars_df_cat.columns:
            cars_df_cat[col] = le.fit_transform(cars_df_cat[col])
        
        fig = px.histogram(cars_df_cat,nbins=30)
        plot_path = os.path.join(output_dir,"histogram_plotly.html")
        fig.write_html(plot_path)
        return plot_path
    except Exception as e:
        logger.error(f"Ошибка при построении интерактивной гистограммы")
        raise
def generate_scatterplot(cars_df,output_dir):
    try:    
        cars_df_cat = cars_df.select_dtypes(include=['object'])
        le = LabelEncoder()
        for col in cars_df_cat.columns:
            cars_df_cat[col] = le.fit_transform(cars_df_cat[col])
        cars_df_cat_col = cars_df_cat.columns
        
        if len(cars_df_cat_col)<2:
            logger.warning(f"Недостаточной колонок для построения scatterplot")
            return
        
        fig = px.scatter(cars_df_cat,x=cars_df_cat_col[0],y = cars_df_cat_col[1],title="Интерактивный scatterplot",hover_data=cars_df_cat.columns)
        plot_path = os.path.join(output_dir,"scatter_plotly.html")
        fig.write_html(plot_path)
        return plot_path
    except Exception as e:
        logger.error(f"Ошибка при построении интерактивных графиков scatterplot {str(e)}")
        raise
def generate_pie(cars_df,output_dir):
    try:
        logger.info(f"Построение круговой диаграммы")
        cars_df_cat = cars_df.select_dtypes(include=['object'])
        if len(cars_df_cat.columns)==0:
            logger.warning(f"Нет категориальных данных")
            return
        cat_col = cars_df_cat.columns[0]
        value_counts = cars_df_cat[cat_col].value_counts().reset_index()
        value_counts.columns = ['category','counts']
        
        fig = px.pie(value_counts,
                     values='counts',
                     names='category',
                     title=f"Распределение по колонке {cat_col}")
        plot_path = os.path.join(output_dir,"pie_plotly.html.")
        fig.write_html(plot_path)
        return plot_path
    except Exception as e:
        logger.error(f"Ошибка при построении круговой интерактивной диаграммы {str(e)}")
        raise
def generate_3d_scatter(cars_df,output_dir):
    try:
        cars_df_cat = cars_df.select_dtypes(include=['object'])
        le = LabelEncoder()
        for col in cars_df_cat.columns:
            cars_df_cat[col] = le.fit_transform(cars_df_cat[col])
        if len(cars_df_cat.columns)<3:
            logger.warning(f"Недостаточно колонок для построения 3d_scatter")
            return
        cars_df_cat_col = cars_df_cat.columns
        fig = px.scatter_3d(cars_df_cat,x = cars_df_cat_col[0],y=cars_df_cat_col[1],z=cars_df_cat_col[2],title="Построение 3d_scatter")
        plot_path = os.path.join(output_dir,"3d_scatter.html")
        fig.write_html(plot_path)
        return plot_path
    except Exception as e:
        logger.error(f"Ошибка при построении 3d_scatter")
        raise
def generate_animated_scatter(cars_df,output_dir):
    try:
        df_transformed = cars_df.copy()
        
        le = LabelEncoder()
        
        for col in cars_df.select_dtypes(include=['object']).columns:
            df_transformed[col] = le.fit_transform(cars_df[col])
        numeric_col = df_transformed.select_dtypes(include=['number']).columns
        
        if len(numeric_col)<4:
            logger.warning("Недостаточно колонок для анимированного scatterplot")
            return
        x_col = numeric_col[0]
        y_col = numeric_col[1]
        size_col = numeric_col[2] if len(numeric_col)>2 else None
        color_col = numeric_col[3] if len(numeric_col)>3 else None
        animation_col = numeric_col[4] if len(numeric_col)>4 else numeric_col[0]
        fig = px.scatter(df_transformed,
                         x=x_col,
                         y=y_col,
                         size=size_col,
                         color=color_col,
                         animation_frame=animation_col,
                         title="Анимированный scatterplot",
                         log_x=True,
                         hover_data=cars_df.columns)
        plot_path = os.path.join(output_dir,"animated.html")
        fig.write_html(plot_path)
        return plot_path
    except Exception as e:
        logger.error(f"Ошибка при построении scatteranimation")
        raise
def generate_table(cars_df,output_dir):
    try:
        logger.info("Создание интерактивной таблицы")
        
        display_df = cars_df.head(100)
        
        fig = go.Figure(data=[go.Table(header=dict(values = list(display_df.columns),
                                                   fill_color = 'paleturquoise',
                                                   align = 'left'),
                                       cells=dict(values=[display_df[col] for col in display_df.columns],
                                                  fill_color = 'lavender',
                                                  ))
                              ])
        fig.update_layout(
            title='Интерактиваня таблица данных',
            autosize=True,
            height=800
        )
        plot_path = os.path.join(output_dir,"table.html")
        fig.write_html(plot_path)
        return plot_path
    except Exception as e:
        logger.error(f"Ошибка при построении интерактивной таблицы {str(e)}")
        raise
def generate_3d_line(cars_df,output_dir):
    try:
        cars_df_cat = cars_df.select_dtypes(include=['object'])
        le = LabelEncoder()
        for col in cars_df_cat.columns:
            cars_df_cat[col] = le.fit_transform(cars_df_cat[col])
            
        cars_df_cat_col = cars_df_cat.columns
        if len(cars_df_cat_col)<3:
            logger.warning("Недостаточно колонок для построения line_3d")
            return
        color_col = cars_df_cat_col[3] if len(cars_df_cat_col)>3 else None
        line_group_col = cars_df_cat_col[4] if len(cars_df_cat_col)>4 else None
        fig = px.line_3d(cars_df_cat,x=cars_df_cat_col[0],y=cars_df_cat_col[1],z=cars_df_cat_col[2],color=color_col,line_group=line_group_col,title="3d линейный график")
        plot_path = os.path.join(output_dir,"line3d.html")
        fig.write_html(plot_path)
        return plot_path
    except Exception as e:
        logger.error(f"Ошибка при построении Line3d {str(e)}")
        raise
# def generate_tube(output_dir):
#     try:
#         # Генерируем более сложные данные
#         x, y, z = np.mgrid[0:5:20j, 0:5:20j, 0:5:20j]
        
#         # Создаем векторное поле с завихрениями
#         u = np.sin(np.pi * x/5) * np.cos(np.pi * y/5)
#         v = -np.cos(np.pi * x/5) * np.sin(np.pi * y/5)
#         w = np.sin(np.pi * z/5)
        
#         fig = go.Figure(data=go.Streamtube(
#             x=x.flatten(),
#             y=y.flatten(),
#             z=z.flatten(),
#             u=u.flatten(),
#             v=v.flatten(),
#             w=w.flatten(),
#             sizemode='absolute',
#             sizeref=0.3,
#             colorscale='Portland',
#             showscale=True
#         ))
        
#         # Важные настройки отображения
#         fig.update_layout(
#             title='Трубка тока',
#             scene=dict(
#                 aspectratio=dict(x=1, y=1, z=1),
#                 camera_eye=dict(x=-1.5, y=-1.5, z=1.5),
#                 xaxis=dict(visible=True),
#                 yaxis=dict(visible=True),
#                 zaxis=dict(visible=True)
#         ))
        
#         plot_path = os.path.join(output_dir, "tube.html")
#         fig.write_html(plot_path, auto_open=False)  # Отключаем автооткрытие
#         return plot_path
#     except Exception as e:
#         logger.error(f"Ошибка при построении трубки тока: {str(e)}")
#         return None

def generate_sunburst(cars_df,output_dir):
    try:
        cars_df_cat = cars_df.select_dtypes(include=['object'])
        if len(cars_df_cat.columns)<2:
            return None
        
        fig = px.sunburst(cars_df_cat,path=cars_df_cat.columns[:3],
                          title="Sunburst диагамма")
        plot_path = os.path.join(output_dir,"sunburst.html")
        fig.write_html(plot_path)
        return plot_path
    except Exception as e:
        logger.error(f"Ошибка при построении sunburst диаграммы")
        raise
def generate_parallel(cars_df,output_dir):
    try:
        le = LabelEncoder()
        df_transformed = cars_df.copy()
        for col in cars_df.select_dtypes(include=['object']).columns:
            df_transformed[col]=le.fit_transform(cars_df[col])
        num_col = df_transformed.select_dtypes(include=['number']).columns
        if len(num_col)<3:
            logger.warning(f"Недостаточно колонок для построения графика")
            return
        fig = px.parallel_coordinates(df_transformed,dimensions=num_col[:5],
                                    color=num_col[0],
                                    title="Параллельные координаты")
        plot_path = os.path.join(output_dir,"parallel.html")
        fig.write_html(plot_path)
        return plot_path
    except Exception as e:
        logger.error(f"Ошибка при построении параллельного графика")
        raise
    
def generate_treemap(cars_df,output_dir):
    try:
        cat = cars_df.select_dtypes(include=['object']).columns
        if len(cat)<2:
            logger.warning("Недостаточно колонок для построения графика")
            return
        fig = px.treemap(cars_df,path=cat[:3],
                         title="treemap иерархия")
        plot_path = os.path.join(output_dir,"treemap.html")
        fig.write_html(plot_path)
        return plot_path
    except Exception as e:
        logger.error(f"Ошибка при построении treemap")
        raise        

def calculate_correlation_matrix(cars_df,output_dir):
    try:
       cars_df_cat = cars_df.select_dtypes(include=['object'])
       le = LabelEncoder()
       for col in cars_df_cat.columns:
           cars_df_cat[col] = le.fit_transform(cars_df_cat[col])
       corr_matr = cars_df_cat.select_dtypes(include=['number']).corr()
       fig = px.imshow(corr_matr,
                       text_auto='.2f',
                       color_continuous_scale='RdBu',
                       zmin=1,zmax=1,
                       title="Матрица корреляций",
                       labels=dict(color="Корреляций"))
       plot_path = os.path.join(output_dir,"corr.html")
       fig.write_html(plot_path)
       return plot_path
    except Exception as e:
        logger.error(f"Ошибка при построении матрицы корреляций")
        raise
   
        
def main():
    parser = argparse.ArgumentParser(description='Анализ данных автомобилей')
    parser.add_argument('file_name', type=str, help='Путь к CSV файлу с данными')
    parser.add_argument('--infocars', action='store_true', help='Вывести информацию о dataset')
    parser.add_argument('--html', action='store_true', help='Создать HTML отчет')
    parser.add_argument('--output_dir', type=str, default='plots', help='Директория для сохранения графиков')
    parser.add_argument('--all', action='store_true', help='Выполнить все действия')
    
    args = parser.parse_args()
    
    cars_df = load_name(args.file_name)
    
    plots = {}
    if args.html or args.all:
        plots = generate_plots(cars_df, args.output_dir)
        temphtml(cars_df, template, plots, args.output_dir)
        logger.info("Создание HTML отчета выполнено успешно")
    
    if args.infocars or args.all:
        infocars(cars_df)

if __name__ == '__main__':
    main()