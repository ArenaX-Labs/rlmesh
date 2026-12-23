// The sketch's Robot (src/robot.cpp) with no host.
#include <Preferences.h>

#include "fake_board.h"

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  const char* address = argv[1];
  Print log;
  auto said = [&](const char* what) {
    bool found = log.printed.find(what) != std::string::npos;
    log.printed.clear();
    return found;
  };
  rlmesh::Robot robot;
  robot.log(log);
  auto wheel = robot.add("wheel", rlmesh::Joints<1>{
                                      .names = {"axle"},
                                      .hz = 50,
                                      .command = rlmesh::Command::Velocity,
                                  });
  auto lid = robot.add("lid", rlmesh::Gripper{.hz = 10, .start = 0.5});
  auto after = [&](auto& part, uint64_t us) {
    clock_us += us;
    return part.due();
  };

  EXPECT((*wheel.due())[0] == 0);
  EXPECT(*lid.due() == 0.5f);
  EXPECT(!after(wheel, 19000) && !lid.due());
  EXPECT(after(wheel, 1000) && !lid.due());
  EXPECT(after(lid, 80000) && wheel.due());
  EXPECT(!wheel.due());
  EXPECT(wheel.stopped());

  EXPECT(!robot.begin("not an address", "cart"));
  EXPECT(said("not started: the address: not host:port"));
  robot.estop();
  EXPECT(said("e-stopped\n") && Preferences::stored && robot.estopped());
  robot.clearEstop();
  EXPECT(!Preferences::stored && !robot.estopped());
  robot.estop();
  log.printed.clear();
  EXPECT(robot.begin(address, "cart"));
  EXPECT(!robot.joined());
  EXPECT(said("still e-stopped") && robot.estopped());
  robot.clearEstop();
  EXPECT(!robot.estopped());
  robot.estop();
  robot.poll();
  EXPECT(said("e-stopped\n"));
  EXPECT(Preferences::stored);
  EXPECT((*after(wheel, 20000))[0] == 0 && wheel.stopped());
  EXPECT(robot.status().estop == 1);

  robot.end();
  Preferences::stored = false;
  EXPECT(robot.estopped());
  EXPECT(robot.begin(address, "cart"));
  EXPECT(robot.estopped());
  EXPECT(!robot.begin("not an address", "cart"));
  EXPECT(robot.estopped());
  links = false;
  EXPECT(!robot.begin(address, "cart"));
  EXPECT(said("no memory for the network"));
  EXPECT(robot.estopped());
  robot.clearEstop();
  EXPECT(said("e-stop cleared"));
  EXPECT(!robot.estopped() && !Preferences::stored);
  robot.estop();
  robot.poll();
  EXPECT(Preferences::stored);

  rlmesh::Robot limited;
  auto arm = limited.add("arm", rlmesh::Joints<1>{.names = {"elbow"},
                                                  .hz = 50,
                                                  .command = rlmesh::Command::Position,
                                                  .limits = {{0.5, 1}}});
  EXPECT((*arm.due())[0] == 0.5f);

  rlmesh::Robot unnamed;
  unnamed.log(log);
  unnamed.add("wheel", rlmesh::Joints<2>{.names = {"axle"}, .hz = 50});
  EXPECT(!unnamed.begin(address, "cart"));
  EXPECT(said("not started: wheel: a name is missing"));
  robot.printStats(log);
  EXPECT(said("robot: away"));
  return failed;
}
