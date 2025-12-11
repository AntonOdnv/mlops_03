import pandas as pd
import numpy as np
from dotenv import load_dotenv
import os

from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker
import csv
from io import StringIO
import joblib


def select(sql, engine):
  with engine.begin() as con:
    query = text(sql)
    return pd.read_sql_query(query, con)


def psql_fast_insert(table, conn, keys, data_iter):

    '''
    **Что делает этот код?**
    Этот код реализует быструю загрузку данных из pandas DataFrame в таблицу PostgreSQL
    с помощью механизма COPY (самый быстрый способ вставки больших объёмов данных в PostgreSQL).

    **Зачем это нужно?**
    - Стандартный to_sql в pandas вставляет данные по одной строке (медленно).
    - С помощью COPY можно загрузить данные **в десятки и сотни раз быстрее** — особенно для больших DataFrame.

    **Когда использовать?**
    - Когда нужно быстро загрузить большой DataFrame в PostgreSQL.
    - Когда важна производительность при импорте данных.
    '''

    # Получение "сырых" соединений и курсора:
    dbapi_conn = conn.connection # создаем низкоуровневый коннектор с БД из SQLAlchemy
    with dbapi_conn.cursor() as cur: # оздаем курсор для выполнения SQL-команд
        s_buf = StringIO() # создаёт буфер в памяти (как файл, но в памяти)
        writer = csv.writer(s_buf) # создаёт CSV-писатель
        writer.writerows(data_iter) # записывает данные из DataFrame в буфер в формате CSV
        s_buf.seek(0) # возвращает указатель в начало буфера (чтобы читать с начала)

        # Формирование SQL-запроса:
        columns = ', '.join('"{}"'.format(k) for k in keys) # формирует строку с именами столбцов для SQL
        # определяем имя таблицы с учётом схемы (если существует)
        if table.schema:
            table_name = '{}.{}'.format(table.schema, table.name)
        else:
            table_name = table.name

        # Формируем команду COPY ... FROM STDIN WITH CSV — это специальная
        # команда PostgreSQL для быстрой загрузки данных из файла (или буфера)
        sql = 'COPY {} ({}) FROM STDIN WITH CSV'.format(
            table_name, columns)
        cur.copy_expert(sql=sql, file=s_buf) # выполняет команду COPY, загружая данные из буфера в таблицу


def load_model():
    loaded_model = joblib.load('model/model.joblib')
    return loaded_model


def main():
    # Загружаем переменные окружения
    load_dotenv('keys.env')

    # Ваш API ключ DeepSeek
    DB_HOST = os.getenv('DB_HOST')
    DB_PORT = os.getenv('DB_PORT')
    DB_NAME = os.getenv('DB_NAME')
    DB_USER = os.getenv('DB_USER')
    DB_PASSWORD = os.getenv('DB_PASSWORD')

    # Поднимаем engine для работы с БД
    engine = create_engine(f'postgresql+psycopg2://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}')
    # Поднимаем сессию 
    # Рекомендуется работать через сессии и закрывать их по завершению операций
    # В противном случае сессия может зависнуть и заблокировать дотсуп к БД
    Session = sessionmaker(bind=engine)
    session = Session()

    # Считываем данные из БД в df
    sql = '''
            select *
            from churn_predictions
        '''
    df = select(sql, engine)

    # В полученном датафрейме отделяем целевую переменную от фичей
    X = df.drop('exited', axis=1)
    y = df['exited']

    # Загружаем модель
    catb = load_model()

    # Предсказываем целевые значения
    predicted_catb = catb.predict(X)

    # Просто для интереса посмотрим метрики
    from sklearn.metrics import (accuracy_score, confusion_matrix, ConfusionMatrixDisplay, f1_score,
                             roc_auc_score, roc_curve, recall_score, precision_score)
    print('-'*50)
    print('Метрика F1:', round(f1_score(y, predicted_catb), 10))
    print('Метрика AUC:',  round(roc_auc_score(y, predicted_catb), 10))
    print('Метрика Recall:',  round(recall_score(y, predicted_catb), 10))
    print('Метрика Precision:',  round(precision_score(y, predicted_catb), 10))
    print('Метрика Accuracy:',  round(accuracy_score(y, predicted_catb), 10))
    print('-'*50)   

    # Восстанавливаем таргет в df и добавляем предсказания
    df['exited'] = y
    df['churn'] = predicted_catb

    # Записываем данные обратно в БД
    df.to_sql('churn_predictions', engine, index=False, if_exists='replace', method=psql_fast_insert)

    # Обязательно рвем сессию по завершению работы 
    session.close()
    engine.dispose()
    
if __name__ == '__main__':
    main()
