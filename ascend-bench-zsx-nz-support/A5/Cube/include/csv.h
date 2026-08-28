/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef BENCHMARK_CSV_H
#define BENCHMARK_CSV_H

#include <vector>
#include <string>
#include <map>
#include <fstream>
#include <iostream>
#include <iomanip>

namespace csv {

class Document {
public:
    Document(const std::string &filePath, char delimiter = ',')
    {
        std::ifstream file(filePath);
        if (!file.is_open()) {
            printf("Open file failed. path = %s", filePath.c_str());
        }

        std::string line;
        std::getline(file, line);
        std::istringstream headerStream(line);
        std::string header;
        size_t index = 0;
        while (std::getline(headerStream, header, delimiter)) {
            columnNameToIndex.insert_or_assign(header, index++);
        }

        while (std::getline(file, line)) {
            std::istringstream lineStream(line);
            std::string cell;
            std::vector<std::string> row;
            row.reserve(index);
            while (std::getline(lineStream, cell, delimiter)) {
                row.push_back(cell);
            }
            data.push_back(row);
        }
        file.close();
    }

    size_t GetRowCount() const
    {
        return data.size();
    }

    template <typename T = std::string>
    T GetCell(const std::string &columnName, const size_t rowIdx) const;

private:
    std::map<std::string, size_t> columnNameToIndex;
    std::vector<std::vector<std::string>> data;
};

template <>
std::string Document::GetCell<std::string>(const std::string &columnName, const size_t rowIdx) const
{
    return data[rowIdx][columnNameToIndex.at(columnName)];
}

template <>
int Document::GetCell<int>(const std::string &columnName, const size_t rowIdx) const
{
    return std::stoi(data[rowIdx][columnNameToIndex.at(columnName)]);
}

template <>
uint32_t Document::GetCell<uint32_t>(const std::string &columnName, const size_t rowIdx) const
{
    return std::stoul(data[rowIdx][columnNameToIndex.at(columnName)]);
}

template <>
size_t Document::GetCell<size_t>(const std::string &columnName, const size_t rowIdx) const
{
    return std::stoull(data[rowIdx][columnNameToIndex.at(columnName)]);
}

template <>
float Document::GetCell<float>(const std::string &columnName, const size_t rowIdx) const
{
    return std::stof(data[rowIdx][columnNameToIndex.at(columnName)]);
}

template <>
double Document::GetCell<double>(const std::string &columnName, const size_t rowIdx) const
{
    return std::stod(data[rowIdx][columnNameToIndex.at(columnName)]);
}
}

#endif // BENCHMARK_CSV_H
