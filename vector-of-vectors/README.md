# Write and read a vector of vectors in a ROOT tree

Use ROOT 6, a compatible C++ compiler, and GNU Make. Put `root-config` on your path.
Run the programs in a directory where ROOT can write its dictionary files.

```sh
make
./generate_vectorofvectors
./read_vectorofvectors
```

The generator uses `RECREATE` to replace `example_saved_VoV.root`.
It writes 100 entries to a `TTree` named `tree` and prints the entry count and the file name.
Both programs use `GenerateDictionary` for the nested vector type.

| Branch | Type | Data in each entry |
| --- | --- | --- |
| `example_double` | `double` | One value |
| `example_vec_double` | `std::vector<double>` | 100 values |
| `example_vecOfVec_double` | `std::vector<std::vector<double>>` | 100 vectors with 100 values each |

The reader prints the scalar, the vector sizes and the first value in each vector branch.
Use the file from the generator. The reader assumes the branch types and nonempty vectors shown above.
Both programs return 1 if they cannot open the file. The reader also returns 1 if it cannot find `tree`.

Run `make clean` to remove the executables. The ROOT file and the generated dictionary files remain in the directory.

The generator is based on [jiafulow’s code sample](https://gist.github.com/jiafulow/8877081e032158471578).
