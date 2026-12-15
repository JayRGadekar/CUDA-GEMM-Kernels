#include <cstdio>

int main()
{
    int sum = 0;
    int mat1[3][3] = {{1, 2, 3}, {4, 5, 6}, {7, 8, 9}};
    int mat2[3][3] = {{1, 2, 3}, {4, 5, 6}, {7, 8, 9}};
    int product[3][3];
    int n = 3, l = 3;
    for(int i = 0; i < n; i++)
    {
        for(int j = 0; j < n; j++)
        {
            for(int k = 0; k < l; k++)
            {
                sum += mat1[i][k] * mat2[k][j];
            }
            product[i][j] = sum;
            sum = 0;
        }
    }
    for(int i = 0; i < n; i++)
    {
        for(int j = 0; j < n; j++)
        {
            printf("%d ", product[i][j]);
        }
    }
}