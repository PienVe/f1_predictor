#!/bin/python
# Getting Data for F1 Prediction Model
##trying to get the data from the Ergast API and the FastF1 API. With this data
##we are create the first machine learning model to predict the race winner

import pandas as pd
from fastf1.ergast import Ergast 
from pathlib import Path
import time

Path('data').mkdir(parents=True, exist_ok=True)

years = list(range(2025, 2027))
#years = [2026]  # For now, only get data for 2024. Add other years once the CSV files are available.

for year in years:
    print(f"Getting data for {year}...", flush=True)
    ergast = Ergast()
    time.sleep(2)  # Wait before making the API request
    race_schedule = ergast.get_race_schedule(year)
    race_results = []

    for _, scheduled_race in race_schedule.sort_values('round').iterrows():
        round_number = int(scheduled_race['round'])
        race = scheduled_race['raceName']
        circuit_id = scheduled_race['circuitId']

        print(
            f"Round {round_number}: {race} getting information...",
            flush=True
        )

        time.sleep(2)

        response = ergast.get_race_results(
            season=year,
            round=round_number
        )

        if not response.content:
            print(
                f"Round {round_number}: {race} has no race results yet. Skipping.",
                "The previously collected races will be saved.",
                flush=True
            )
            break

        temp = response.content[0].copy()
        temp['round'] = round_number
        temp['race'] = race.removesuffix(' Grand Prix')
        temp['circuitId'] = circuit_id
        for col in ['position', 'points', 'grid', 'laps', 'status', 
                    'driverNumber', 'driverCode', 'givenName', 'familyName', 
                    'constructorId', 'constructorName', 'totalRaceTimeMillis', 
                    'totalRaceTime', 'fastestLapRank', 'fastestLapNumber', 
                    'fastestLapTime', 'fastestLapAvgSpeedUnits', 
                    'fastestLapAvgSpeed']:
            if col not in temp.columns:
                temp[col] = None
        temp = temp[['position', 'points', 'grid', 'laps', 'status', 
                     'driverNumber', 'driverCode', 'givenName', 'familyName', 
                     'constructorId', 'constructorName', 'totalRaceTimeMillis', 
                     'totalRaceTime', 'fastestLapRank', 'fastestLapNumber', 
                     'fastestLapTime', 'fastestLapAvgSpeedUnits', 'fastestLapAvgSpeed', 
                     'round', 'race', 'circuitId']]
        race_results.append(temp)
        print("Race data received", flush=True)

    # Append all races into a single dataframe
    race_results_df = pd.concat(race_results, ignore_index=True)
    #Add the year column to the dataframe
    race_results_df['year'] = year

    #Sort the dataset based on the round and driverCode columns
    sorted_results_df = race_results_df.sort_values(
        by=['round', 'driverCode']
    )

    sorted_results_df.to_csv(
        f'data/race_results_{year}.csv',
        index=False
    )