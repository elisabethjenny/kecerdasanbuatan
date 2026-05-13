using CSV
using DataFrames
using Statistics
using Plots
using GLM

# Membaca dataset
df = CSV.read("spotify_2014_2020_dataset.csv", DataFrame)

# Menampilkan 5 data awal
println(first(df, 5))

# Statistik popularity
println(mean(df.popularity))
println(maximum(df.popularity))
println(minimum(df.popularity))

# Histogram
histogram(df.popularity,
    title="Distribusi Popularitas",
    xlabel="Popularity",
    ylabel="Jumlah Lagu")

savefig("histogram.png")

# Scatter plot
scatter(df.energy, df.popularity,
    xlabel="Energy",
    ylabel="Popularity",
    title="Hubungan Energy dan Popularity")

savefig("scatter.png")

# Model machine learning
model = lm(@formula(popularity ~ danceability + energy + loudness), df)

println(coef(model))

# Evaluasi model
y_pred = predict(model)

println(cor(df.popularity, y_pred))