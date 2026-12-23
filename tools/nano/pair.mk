# Only the Nano launcher can take ownership of an authenticated link.
.PHONY: nano-pair
nano-pair: $(HEADERS) $(BENCH_INPUTS)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(REQUIRED_FLAGS) $(BUILD_FLAGS) $(COMPUTE_FLAGS) \
	    -DFR_NANO_PAIR=1 -DFR_BENCH_BUILD='"$(BENCH_DIGEST)"' -Isrc \
	    tools/nano/pair.c $(CORE) $(LDFLAGS) $(LDLIBS) $(HW_LIBS) -o "$(PAIR_OUT)"
