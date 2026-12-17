#pragma once

#if defined(__linux__)
#include <cerrno>
#include <fcntl.h>

class bonsai_ddr_lease {
    std::mutex mutex;
    std::condition_variable changed;
    std::thread worker;
    std::string path;
    pid_t guardian = 0;
    unsigned active = 0;
    bool enabled = false, raised = false, exiting = false, trace = false;
    std::chrono::steady_clock::time_point idle_since;

    bool vote(bool peak) {
        const int fd = open(path.c_str(), O_WRONLY | O_CLOEXEC);
        if (fd < 0) return false;
        const char * value = peak ? "2736\n" : "0\n";
        const size_t length = peak ? 5 : 2;
        ssize_t count;
        do { count = write(fd, value, length); } while (count < 0 && errno == EINTR);
        close(fd);
        if (trace) fprintf(stderr, "Bonsai DDR vote: %s", value);
        return count == (ssize_t) length;
    }

    void run() {
        std::unique_lock<std::mutex> lock(mutex);
        while (!exiting) {
            changed.wait(lock, [this] { return exiting || (raised && active == 0); });
            if (exiting) break;
            const auto idle = idle_since;
            const auto deadline = idle + std::chrono::milliseconds(100);
            if (changed.wait_until(lock, deadline, [this, idle] { return exiting || active != 0 || idle_since != idle; })) continue;
            if (!vote(false)) {
                fprintf(stderr, "Bonsai DDR automatic restore failed; guardian will retry on exit\n");
                enabled = false;
            }
            raised = false;
        }
    }

public:
    bonsai_ddr_lease() {
        const char * control = getenv("BONSAI_DDR_CONTROL");
        const char * parent = getenv("BONSAI_DDR_GUARD_PID");
        if (!control || !*control || !parent) return;
        char * end = nullptr;
        long parsed = strtol(parent, &end, 10);
        if (!end || *end || parsed <= 1 || parsed != getppid()) return;
        guardian = (pid_t) parsed;
        path = control;
        if (access(path.c_str(), W_OK) != 0) return;
        trace = getenv("BONSAI_DDR_TRACE") != nullptr;
        enabled = true;
        worker = std::thread([this] { run(); });
        fprintf(stderr, "Bonsai DDR lease enabled: 2736 MHz; idle release 100 ms\n");
    }

    ~bonsai_ddr_lease() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            exiting = true;
            changed.notify_all();
        }
        if (worker.joinable()) worker.join();
        if (raised) vote(false);
    }

    bool begin() {
        std::lock_guard<std::mutex> lock(mutex);
        if (!enabled) return false;
        if (getppid() != guardian) {
            if (raised) vote(false);
            raised = false;
            enabled = false;
            return false;
        }
        if (!raised) {
            if (!vote(true)) {
                fprintf(stderr, "Bonsai DDR peak request failed; using automatic DDR\n");
                enabled = false;
                return false;
            }
            raised = true;
        }
        ++active;
        changed.notify_all();
        return true;
    }

    void end() {
        std::lock_guard<std::mutex> lock(mutex);
        if (--active == 0) idle_since = std::chrono::steady_clock::now();
        changed.notify_all();
    }

    static bonsai_ddr_lease & instance() {
        static bonsai_ddr_lease lease;
        return lease;
    }
};

struct bonsai_ddr_scope {
    bool active = bonsai_ddr_lease::instance().begin();
    ~bonsai_ddr_scope() { if (active) bonsai_ddr_lease::instance().end(); }
};
#else
struct bonsai_ddr_scope {};
#endif
