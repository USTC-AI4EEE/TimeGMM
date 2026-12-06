import csv
import random

from datetime import datetime, timedelta



def get_next(value):
    rd = random.random()

    if value == 0:
        ret = 0 if rd < 0.5 else 1
    
    elif value >= 1 and value != 4:
        if rd < 1 / 3:
            ret = value - 1
        elif rd < 2 / 3:
            ret = value
        else:
            ret = value + 1

    elif value == 4:
        ret = 3 if rd < 0.5 else 4

    return ret


def generate_csv(start_date, hours, filename="output.csv"):
    with open(filename, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['date', 'VAR1', 'VAR2'])
        
        current_time = datetime.strptime(start_date, "%Y-%m-%d %H:%M:%S")

        current_value_1 = 2
        current_value_2 = 2
        
        for i in range(hours):
            if i % 24 == 0:
                current_value_1 = get_next(current_value_1)
                current_value_2 = get_next(current_value_2)

            writer.writerow([current_time.strftime("%Y-%m-%d %H:%M:%S"), float(current_value_1) + random.random() * 0.2, float(current_value_2)+ random.random() * 0.2])

            current_time += timedelta(hours=1)


if __name__ == "__main__":
    generate_csv("2025-01-01 00:00:00", 49152, "datasets/_mydatasets/TengyuanLiu/mydataset.csv")