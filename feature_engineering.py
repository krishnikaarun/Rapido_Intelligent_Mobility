import pandas as pd

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df['booking_time'] = pd.to_datetime(df['booking_time'], errors='coerce')

    # Use booking_value as the fare if available, otherwise fall back to base_fare.
    if 'booking_value' in df.columns:
        df['fare'] = df['booking_value'].fillna(0.0)
    else:
        df['fare'] = df.get('base_fare', 0.0).fillna(0.0)

    # Use ride distance and actual ride time when available.
    distance_col = 'ride_distance_km'
    duration_col = 'actual_ride_time_min' if 'actual_ride_time_min' in df.columns else 'estimated_ride_time_min'
    df[distance_col] = df[distance_col].fillna(0.0)
    df[duration_col] = df[duration_col].fillna(0.0)

    # Fare per KM
    df['fare_per_km'] = df['fare'] / (df[distance_col] + 1e-5)

    # Fare per Minute
    df['fare_per_min'] = df['fare'] / (df[duration_col] + 1e-5)

    # Rush Hour Flag (7–9 AM, 5–8 PM)
    df['rush_hour_flag'] = df['booking_time'].dt.hour.isin([7, 8, 9, 17, 18, 19, 20]).astype(int)

    # Long Distance Flag
    df['long_distance_flag'] = (df[distance_col] > 15).astype(int)

    # Location Pair (Pickup + Drop)
    df['location_pair'] = df['pickup_location'].astype(str) + '_' + df['drop_location'].astype(str)

    # Surge flag
    df['surge_flag'] = (df.get('surge_multiplier', 1.0) > 1.0).astype(int)

    # Completed rides flag
    df['completed_ride_flag'] = (df.get('booking_status', '').astype(str).str.lower() == 'completed').astype(int)

    return df

if __name__ == "__main__":
    # Load cleaned bookings file
    bookings = pd.read_csv("cleaned_data/bookings.csv", parse_dates=['booking_time'])
    
    # Apply feature engineering
    engineered = add_features(bookings)
    
    # Save engineered dataset
    engineered.to_csv("cleaned_data/bookings_features.csv", index=False)
    print("Feature engineering complete. Saved to cleaned_data/bookings_features.csv")
