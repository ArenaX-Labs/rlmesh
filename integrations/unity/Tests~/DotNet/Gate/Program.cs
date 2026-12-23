using System;
using System.Threading.Tasks;
using RLMesh;
using RLMesh.Unity;

static class Program
{
    static int Main(string[] args) => Gate.Run(args, (env, address) =>
    {
        MainThread.Claim();
        var server = new EnvServer(new MainThreadEnv(env), address);
        server.Start();
        Console.WriteLine($"listening on {server.Address}");
        var eof = Task.Run(Console.In.ReadToEnd);
        while (!eof.IsCompleted) MainThread.Pump();
        MainThread.Stop(server);
    });
}
