from jinja2 import Environment, FileSystemLoader
import pandas as pd
from datetime import datetime
env = Environment(loader=FileSystemLoader('.'))
template = env.get_template('template.html')

data = pd.DataFrame({
    'Name': ['Alice','Bob','Oleg'],
    'Age': [25,30,35],
    'Salary':[50000,60000,70000]
})

html = template.render(
    title = "Расширенный отчет",
    date = datetime.now().strftime("%Y-%m-%d %H:%M"),
    table = data.to_html(index=False,classes='my-table'),
    font_family = "Arial,sans-serif",
    comments = "Данные предварительные,требуют проверки"
)

with open('advenced_report.html','w',encoding='utf-8') as f:
    f.write(html)