using Microsoft.ML;

namespace NameGeneratorNN;

public class NameGenerator
{
    private readonly NameRNN _model;
    private readonly DataProcessor _dataProcessor;
    private readonly Random _random;
    private readonly string[] _labelNames;
    private const int MaxLength = 20;

    public NameGenerator(NameRNN model, DataProcessor dataProcessor)
    {
        _model = model;
        _dataProcessor = dataProcessor;
        _random = new Random();
        
        // Get the label names from the model to map scores to characters correctly
        _labelNames = _model.GetLabelNames();
    }

    public string GenerateName(double temperature = 0.07)
    {
        var predictionEngine = _model.GetPredictionEngine();
        var result = new List<char>();
        var context = _dataProcessor.StartToken.ToString();

        for (int i = 0; i < MaxLength; i++)
        {
            var input = new CharSequence { Context = context, NextChar = "" };
            var prediction = predictionEngine.Predict(input);

            if (string.IsNullOrEmpty(prediction.PredictedChar) || prediction.Scores.Length == 0)
                break;

            char nextChar;
            if (temperature > 0)
            {
                nextChar = SampleFromDistribution(prediction.Scores, temperature);
            }
            else
            {
                nextChar = prediction.PredictedChar[0];
            }

            if (nextChar == _dataProcessor.EndToken)
                break;

            if (nextChar != _dataProcessor.StartToken)
                result.Add(nextChar);

            context += nextChar;
            if (context.Length > _dataProcessor.ContextLength)
                context = context.Substring(context.Length - _dataProcessor.ContextLength);
        }

        return string.Join("", result);
    }

    private char SampleFromDistribution(float[] scores, double temperature)
    {
        // Apply temperature scaling and convert to probabilities
        var maxScore = scores.Max();
        var expScores = scores.Select(s => Math.Exp((s - maxScore) / temperature)).ToArray();
        var sumExp = expScores.Sum();
        var probabilities = expScores.Select(e => e / sumExp).ToArray();

        // Sample from the distribution
        var randomValue = _random.NextDouble();
        var cumulative = 0.0;
        for (int i = 0; i < probabilities.Length; i++)
        {
            cumulative += probabilities[i];
            if (randomValue <= cumulative)
            {
                // Use the actual label name from the model instead of DataProcessor mapping
                return _labelNames[i].Length > 0 ? _labelNames[i][0] : '\0';
            }
        }

        // Fallback to last character (should rarely happen)
        return _labelNames[probabilities.Length - 1].Length > 0 ? _labelNames[probabilities.Length - 1][0] : '\0';
    }
}
