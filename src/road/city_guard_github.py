import matplotlib.pyplot as plt

# Data
models = ['Base Model', 'Road Prediction', 'Streetlight Prediction']
accuracy = [92, 94, 86]

# Create bar chart
plt.figure()
plt.bar(models, accuracy)

# Labels and title
plt.xlabel('Models')
plt.ylabel('Accuracy (%)')
plt.title('Accuracy Comparison with Base Model')

# Show values on top of bars
for i in range(len(models)):
    plt.text(i, accuracy[i], str(accuracy[i]) + '%', ha='center')

# Save image
plt.savefig('figure_6_4.png')

# Display graph
plt.show()