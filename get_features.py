import joblib

r = joblib.load(r'C:\Users\barat\Desktop\city_guard\models\road\road_random_forest.pkl')
s = joblib.load(r'C:\Users\barat\Desktop\city_guard\models\streetlight\streetlight_model.pkl')

with open('features_list.txt', 'w') as f:
    f.write('Road Model Features:\n')
    f.write(','.join(r.feature_names_in_ if hasattr(r, 'feature_names_in_') else ['unknown']))
    f.write('\n\nStreetlight Model Features:\n')
    f.write(','.join(s.feature_names_in_ if hasattr(s, 'feature_names_in_') else ['unknown']))
