var inputFile = "forenames.csv";
var outputFile = "names.txt";

var validNames = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

foreach (var line in File.ReadLines(inputFile).Skip(1))
{
    var parts = line.Split(',');
    if (parts.Length < 4) continue;
    
    var name = parts[0].Trim();
    
    if (int.TryParse(parts[3], out var count) && count > 10 
        && name.Length >= 3 && IsValidName(name))
    {
        validNames.Add(name);
    }
}

File.WriteAllLines(outputFile, validNames);

Console.WriteLine($"Processed {validNames.Count} unique valid names to {outputFile}");

static bool IsValidName(string name)
{
    foreach (char c in name)
    {
        if (!((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')))
        {
            return false;
        }
    }
    return true;
}
