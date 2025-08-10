import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import argparse
import logging
from sklearn.preprocessing import LabelEncoder
import seaborn as sns
import yaml
import plotly.express as px
import plotly.graph_objects as go
logging.basicConfig(
    level = logging.INFO,
    format= '%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('data_analysis_jobs.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

def load_config(config_path="config.yaml"):
    with open(config_path) as f:
        return yaml.safe_load(f)



def load_name(file_name):
    try:
        df = pd.read_csv(file_name)
        if df.empty:
            logger.error("Файл пуст")
            raise ValueError("файл пуст")
        logger.info(f"Успешно загружен {len(df)} строк")
        return df
    except FileNotFoundError as e:
        logger.error(f"Файл не найден: {file_name}")
        raise FileNotFoundError(f"Файл {file_name} не найден") from e
    except UnicodeDecodeError:
        logger.warning("Обнаружена проблема с кодировкой,пробуем cp=1251")
        try:
            return pd.read_csv(file_name,encoding='cp1251')
        except Exception as e:
            logger.error("НЕ удалось деоидроовать файл")
            raise ValueError("Не удалось деодировать файл выполните другую кодировку")
def infojobs(jobs_df):
    try:
        logger.info("Информация о dataset_jobs")
        print(jobs_df.info())
        print(jobs_df.head(5))
        print(jobs_df.describe())
        print(jobs_df.shape)
    except Exception as e:
        logger.error(f"Не удалось выполнить {str(e)}")
        raise
def infojobscat(jobs_df):
    try:
        logger.info("Информация о категорианльых данных jobs_df")
        jobs_df_car = jobs_df.select_dtypes(include=['object'])
        print(len(jobs_df_car.columns))
    except Exception as e:
        logger.error(f"Ошибка в построении категориальных данных {str(e)}")
        raise

def check_data_qualitity(jobs_df):
    logger.info(f"Проверка качества данных:")
    logger.info(f"Пропущенные значения:\n{jobs_df.isnull().sum()}")
    logger.info(f"Дубликаты: {jobs_df.duplicated().sum()}")
def heatmapcat(jobs_df,save_path):
    try:
        config = load_config()
        params = config['plots']['heatmap']
        logger.info("Отбор категориальных данных")
        jobs_df_cat = jobs_df.select_dtypes(include=['object'])
        logger.info("ПРеобразование категориальнхы данных в численные с помощью LabelEncoder")
        le = LabelEncoder()
        for col in jobs_df_cat.columns:
            jobs_df_cat[col]=le.fit_transform(jobs_df_cat[col])
        logger.info("Успешное преобразование категориальных данных")
        logger.info(f"Построение тепловой карты, с сохранением в  {save_path}")
        plt.figure(figsize=params['figsize'])
        sns.heatmap(jobs_df_cat.corr(),annot=True,cbar=True,cmap=params['cmap'],fmt='.2f')
        plt.savefig(save_path)
        logger.info("Тепловая карта выполнена успешна")
        plt.show()       
    except Exception as e:
        logger.error(f"Ошибка в построении тепловой карты {str(e)}")
        raise
def hisplotcat(jobs_df,save_path):
    try:
        config = load_config()
        params = config['plots']['histplot']
        logger.info("Преобразование категораильных данных для гисограммы")
        jobs_df_cat = jobs_df.select_dtypes(include=['object'])
        le = LabelEncoder()
        for col in jobs_df_cat.columns:
            jobs_df_cat[col]=le.fit_transform(jobs_df_cat[col])
        logger.info("Успешное выполнение преобразования данных")
        logger.info(f"Создание гистограммы с сохранением в путь {save_path}")
        fig,axes = plt.subplots(4,4,figsize=(20,20))
        axes_flatten = axes.flatten()
        for i,col in enumerate(jobs_df_cat.columns):
            sns.histplot(data=jobs_df_cat,x=col,kde=params['kde'],bins=params['bins'],ax=axes_flatten[i])
            axes_flatten[i].set_title(f'{col}')
            axes_flatten[i].set_xlabel('')
            axes_flatten[i].grid(True,axis='y',linestyle='--',alpha=0.7)
            axes_flatten[i].tick_params(axis='x',rotation=45)
        for j in range(i+1,len(axes_flatten)):
            axes_flatten[j].axis('off')
        plt.tight_layout(pad=5.0)
        plt.savefig(save_path)
        logger.info("Успешное выполнение построения гистограммы")
        plt.show()      
    except Exception as e:
        logger.error(f"Ошибка в построении гистограммы {str(e)}")
        raise
def boxplotcat(jobs_df,save_path):
    try:
        config = load_config()
        params = config['plots']['boxplot']
        logger.info("Преобразование категориальных данных для построения боксплотов")
        jobs_df_cat = jobs_df.select_dtypes(include=['object'])
        le = LabelEncoder()
        for col in jobs_df_cat.columns:
            jobs_df_cat[col]=le.fit_transform(jobs_df_cat[col])
        logger.info("Успешное преобразование категориальных данных")
        logger.info(f"Построение боксплотов с сохранением в путь {save_path}")
        fig,axes = plt.subplots(4,4,figsize=params['figsize'])
        axes_flatten = axes.flatten()
        for i,col in enumerate(jobs_df_cat.columns):
            sns.boxplot(data=jobs_df_cat,x=col,ax=axes_flatten[i],orient=params['orient'],palette=params['palette'],linewidth=params['linewidth'])
            axes_flatten[i].set_title(f'{col}')
            axes_flatten[i].set_xlabel('')
            axes_flatten[i].tick_params(axis='x',rotation=45)
        for j in range(i+1,len(axes_flatten)):
            axes_flatten[j].axis('off')
        plt.tight_layout(pad=5.0)
        plt.savefig(save_path)
        logger.info("Успешное построение боксплотов")
        plt.show()    
    except Exception as e:
        logger.error(f"Ошибка в построении боксплота {str(e)}")
        raise   
def violenplotcat(jobs_df,save_path):
    try:
        config = load_config()
        params = config['plots']['violenplot']
        logger.info("Преобразование категориальных данныз для построения скрипчатых графиков")
        jobs_df_cat = jobs_df.select_dtypes(include=['object'])
        le = LabelEncoder()
        for col in jobs_df_cat.columns:
            jobs_df_cat[col]=le.fit_transform(jobs_df_cat[col])
        logger.info("Успешное преобразование категориальных данных")
        logger.info("Построение скрипчатых графиков с сохранением в путь {save_path}")
        fig,axes = plt.subplots(4,4,figsize=params['figsize'])
        axes_flatten = axes.flatten()
        for i,col in enumerate(jobs_df_cat.columns):
            sns.violinplot(data=jobs_df_cat,x=col,ax=axes_flatten[i],inner=params['inner'],palette=params['palette'],split=params['split'])
            axes_flatten[i].set_title(f'{col}')
            axes_flatten[i].set_xlabel('')
            axes_flatten[i].tick_params(axis='x',rotation=45)
        for j in range(i+1,len(axes_flatten)):
            axes_flatten[j].axis('off')
        plt.tight_layout(pad=5.0)
        plt.savefig(save_path)
        logger.info("Успешное выполнение скрипчатых графиков")
        plt.show()
    except Exception as e:
        logger.error(f"Ошибка при построении скрипчатых графиков {str(e)}")
        raise
def pairplotcat(jobs_df,save_path):
    try:
        config = load_config()
        params = config['plots']['pairplot']
        logger.info("Построени графиков с сохранение в путь {save_path}")
        plt.figure(figsize=params['figsize'])
        sns.pairplot(jobs_df,diag_kind=params['diag_kind'],palette=params['palette'])
        plt.savefig(save_path)
        logger.info("Успешное построение графиков")
        plt.show()
    except Exception as e:
        logger.error(f"Ошибка при построении графиков {str(e)}")
        raise
def regplotcat(jobs_df,save_path):
    try:
        config = load_config()
        params = config['plots']['regplot']
        logger.info("Преобразование категориальных данных для построения графиков линейно регресии")
        jobs_df_cat = jobs_df.select_dtypes(include=['object'])
        le = LabelEncoder()
        for col in jobs_df_cat:
            jobs_df_cat[col]=le.fit_transform(jobs_df_cat[col])
        logger.info("Успешное выполнение преобразования")
        logger.info(f"Построение графиков линейно регресси с сохранением в путь {save_path}")
        fig,axes = plt.subplots(4,4,figsize=(20,20))
        axes_flatten = axes.flatten()
        jobs_df_col = jobs_df_cat.columns
        x_col = jobs_df_col[0]
        for i,y_col in enumerate(jobs_df_col):
            sns.regplot(x=x_col,y=y_col,data=jobs_df_cat,line_kws=params['line_kws'],scatter_kws=params['scatter_kws'],ax=axes_flatten[i])
            axes_flatten[i].set_title(f'{col}')
            axes_flatten[i].set_xlabel('')
            axes_flatten[i].grid(True,axis='y',linestyle='--',alpha=0.7)
            axes_flatten[i].tick_params(axis='x',rotation=45)
        for j in range(i+1,len(axes_flatten)):
            axes_flatten[j].axis('off')
        plt.tight_layout(pad=5.0)
        plt.savefig(save_path)
        logger.info("Успешное выполнение создания скрипчатых графиков")
        plt.show()
    except Exception as e:
        logger.error(f"Ошибка в построении  графиков линейной регресии {str(e)}")
        raise
def interactive_hisplot(jobs_df,save_path):
    jobs_df_num = jobs_df.select_dtypes(include=['number'])
    fig = px.histogram(jobs_df_num,nbins=30)
    fig.write_html(save_path)

def interactive_scatterplot(jobs_df,save_path):
    try:
        jobs_df_cat = jobs_df.select_dtypes(include=['object'])
        le = LabelEncoder()
        for col in jobs_df_cat.columns:
            jobs_df_cat[col]=le.fit_transform(jobs_df_cat[col])
        jobs_df_cat_col = jobs_df_cat.columns    
        
        if len(jobs_df_cat_col)<2:
            logger.warning(f"Недостаточно числовых колонок для построения scatterplot")
            return
        
        fig = px.scatter(jobs_df,x=jobs_df_cat_col[0],y=jobs_df_cat_col[1],title="Интерактивный scatterplot",hover_data=jobs_df.columns)
        fig.write_html(save_path)
        logger.info(f"Интерактивный график сохранен в {save_path}")
    except Exception as e:
        logger.error(f"Ошибка в построение scatterplot {str(e)}")
        raise    
def interactive_pie(jobs_df,save_path):
    try:
        logger.info(f"Построение круговой диаграммы")
        jobs_df_cat = jobs_df.select_dtypes(include=['object'])
        if len(jobs_df_cat.columns)==0:
            logger.warning(f"Нет категориальных данных для построения круговой диграммы")
            return
        categor_col = jobs_df_cat.columns[0]
        
        value_counts = jobs_df_cat[categor_col].value_counts().reset_index()
        value_counts.columns = ['category','count']
        
        fig = px.pie(value_counts,
                     values='count',
                     names='category',
                     title=f"Распределение по колонке {categor_col}")
        fig.write_html(save_path)
        logger.info(f"Построение круговой диаграммы выполненно успешно а так же сохранено в {save_path}")
    except Exception as e:
        logger.error(f"Ошибка при построении столбчатой диграммы для категориальных данных {str(e)}")
        raise
def ineractive_3d_scatter(jobs_df,save_path):
    try:
        logger.info(f"Построение трехмерного графика")
        
        jobs_df_cat = jobs_df.select_dtypes(include=['object'])
        le = LabelEncoder()
        for col in jobs_df_cat.columns:
            jobs_df_cat[col]=le.fit_transform(jobs_df_cat[col])
        jobs_df_cat_col = jobs_df_cat.columns
        if len(jobs_df_cat_col)<3:
            logger.warning(f"Недостаточно колонок для построения трехмерного графика")
            return
        fig = px.scatter_3d(jobs_df,x=jobs_df_cat_col[0],y=jobs_df_cat_col[1],z=jobs_df_cat_col[3],title="Построение 3D scatterplot")
        fig.write_html(save_path)
    except Exception as e:
        logger.error(f"Ошибка в построении 3D scatterplot {str(e)}")
        raise
    
def ineractive_animated_scatter(jobs_df,save_path):
    try:
        logger.info(f'Создание графика scatterplot в виде анимации')
        
        df_transformed = jobs_df.copy()
        
        le = LabelEncoder()
        
        for col in jobs_df.select_dtypes(include=['object']):
            df_transformed[col]=le.fit_transform(jobs_df[col])
            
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
                         title="Анимированный sctterplot",
                         log_x=True,
                         hover_data=jobs_df.columns)
        fig.write_html(save_path)
    except Exception as e:
        logger.error(f"Ошибка в построении анимации scatterplot")
        raise            

def interactive_table(jobs_df,save_path):
    try:
        logger.info(f'Создание интерактивной таблицы')
        
        display_df = jobs_df.head(100)
        
        fig = go.Figure(data=[go.Table(header=dict(values=list(display_df.columns),
                                                   fill_color = 'paleturquoise',
                                                   align = 'left'),
                                       cells=dict(values=[display_df[col] for col in display_df.columns],
                                                  fill_color = 'lavender',
                                                  align='left'))
                              ])
        fig.update_layout(
            title='Интерактивная таблица данных',
            autosize=True,
            height=800
        )
        fig.write_html(save_path)
        logger.info(f"Интерактиваная таблица сохранена в {save_path}")
    except Exception as e:
        logger.error(f"Ошибка при построении интерактивной талбци {str(e)}")
        raise
def main():
    try:
        logger.info("Запуск анализа данных")
        parser = argparse.ArgumentParser(description='Создание графиков')
        parser.add_argument('file_name',type=str,help='Путь к файлу сsv')
        parser.add_argument('--infojobs',action='store_true',help='Информация о Dataset jobs_df')
        parser.add_argument('--infojobscat',action='store_true',help='Информация о категориальных данных')
        parser.add_argument('--heatmapcat',action='store_true',help='Создание тепловой карты')
        parser.add_argument('--hisplotcat',action='store_true',help='Создание гистограммы категориальных данных')
        parser.add_argument('--boxplotcat',action='store_true',help='Создание боксплотов для категориальных данных')
        parser.add_argument('--violenplotcat',action='store_true',help='Создание скрипчатых графиков')
        parser.add_argument('--pairplotcat',action='store_true',help='Создание графиков для категориальных данных')
        parser.add_argument('--regplotcat',action='store_true',help='Создание графиков линейно регресии для категориальных данных')
        parser.add_argument('--check_data_qualitity',action='store_true',help='проверка пропущенных значений и дубликатов')
        parser.add_argument('--interactive_hisplot',action='store_true',help='Создание интерактивной гистограммы в HTML формате')
        parser.add_argument('--interactive_scatterplot',action='store_true',help='Создание интерактивного графика scatterplot')
        parser.add_argument('--interactive_pie',action='store_true',help='Создание круговой диаграммы')
        parser.add_argument('--ineractive_3d_scatter',action='store_true',help='Создание тремхерного графика 3D scatterplot')
        parser.add_argument('--ineractive_animated_scatter',action='store_true',help='Создание анимации scatterplot')
        parser.add_argument('--interactive_table',action='store_true',help='Создание интерактивной таблицы')
        parser.add_argument('--all',action='store_true',help='Запуск всеч графиков и иноформации о datasetjobs')
        parser.add_argument('--allhtml',action='store_true',help='Построение всех интерактивных графиков')
        parser.add_argument('--output_dir',type=str,default='./',help='Путь сохранения графиков')
        
        
        args = parser.parse_args()
        logger.info(f"Параметры запуска: {vars(args)}")
        jobs_df = load_name(args.file_name)
        if args.all:
            logger.info("Запуск полного анализа")
            heatmapcat(jobs_df,f'{args.output_dir}./heatmapcat.pdf')
            hisplotcat(jobs_df,f'{args.output_dir}./hisplotcat.pdf')
            boxplotcat(jobs_df,f'{args.output_dir}./boxplotcat.pdf')
            violenplotcat(jobs_df,f'{args.output_dir}./violneplot.pdf')
            pairplotcat(jobs_df,f'{args.output_dir}./pairplotcat.pdf')
            regplotcat(jobs_df,f'{args.output_dir}./replocat.pdf')
            infojobs(jobs_df)
            infojobscat(jobs_df)
            check_data_qualitity(jobs_df)
            interactive_hisplot(jobs_df,f'{args.output_dir}./interactive_histplot.html')
            interactive_scatterplot(jobs_df,f'{args.output_dir}./interactive_scatter.html')
        if args.allhtml:
            interactive_hisplot(jobs_df,f'{args.output_dir}./ineractive_hisplot.html')
            interactive_scatterplot(jobs_df,f'{args.output_dir}./interactive_scatterplot.html')
            interactive_pie(jobs_df,f'{args.output_dir}./interactive_pie.html')
            ineractive_3d_scatter(jobs_df,f'{args.output_dir}./interactive_3d.html')
            ineractive_animated_scatter(jobs_df,f'{args.output_dir}./interactive_anim.html')
            interactive_table(jobs_df,f'{args.output_dir}./intaractive_table.html')
        else:
            if args.heatmapcat:
                heatmapcat(jobs_df,f'{args.output_dir}/heatmapcat.pdf')
        logger.info("Анализ успешно завершен")
    except Exception as e:
        logger.critical(f"Критическая ошибка: {str(e)}",exc_info=True)
        raise
if __name__ == "__main__":
    main()