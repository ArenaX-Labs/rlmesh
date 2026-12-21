using System;
using RLMesh;

static class Program
{
    static int Main(string[] args) => Gate.Run(args, (env, address) =>
    {
        using var server = new EnvServer(env, address);
        server.Start();
        Console.WriteLine($"listening on {server.Address}");
        Console.In.ReadToEnd();
        server.Shutdown();
    });
}
