from abc import ABCMeta
from abc import abstractmethod
import numpy as np
from gmpy2 import popcount

# int.bit_count (Python >= 3.10) avoids the conversion to an mpz
_count_ones = int.bit_count if hasattr(int, 'bit_count') else popcount
from sys import byteorder

from bitarray import bitarray


class BitarrayBackend(metaclass=ABCMeta):
    """ Backend class for handling different libraries used for the array of
    bits representations and their related computations.

    """

    def __init__(self, n, classes):
        self.n = n
        self.classes = classes
        self.n_classes = len(classes)

    @abstractmethod
    def generate_ones(self):
        """

        :return:
        """

    @abstractmethod
    def generate_zeros(self):
        """

        :return:
        """

    @abstractmethod
    def get_length(self, array):
        """

        :param array:
        :return:
        """

    @abstractmethod
    def get_number_ones(self, array):
        """

        :param array:
        :return:
        """

    @abstractmethod
    def get_complement(self, array, ones=None):
        """

        :param ones:
        :param array:
        :return:
        """


    @abstractmethod
    def get_array(self, bool_array):
        """

        :param array:
        :return:
        """

    @abstractmethod
    def get_bool_array(self, array):
        """Inverse of :meth:`get_array`: boolean numpy array of length n."""


class PythonIntArray(BitarrayBackend):
    def generate_ones(self):
        return int.from_bytes(
            np.packbits(np.ones(self.n, dtype=bool)),
            byteorder=byteorder)

    def generate_zeros(self):
        return int.from_bytes(
            np.packbits(np.zeros(self.n, dtype=bool)),
            byteorder=byteorder)

    def get_length(self, array):
        return array.bit_length()

    def get_number_ones(self, array):
        return _count_ones(array)

    def get_complement(self, array, ones=None):
        return array ^ ones

    def get_array(self, bool_array):
        return int.from_bytes(np.packbits(bool_array),
                              byteorder=byteorder)

    def get_bool_array(self, array):
        n_bytes = (self.n + 7) // 8
        bits = np.unpackbits(np.frombuffer(
            array.to_bytes(n_bytes, byteorder=byteorder), dtype=np.uint8))
        return bits[:self.n].astype(bool)


class BitArray(BitarrayBackend):
    def generate_ones(self):
        b_array = bitarray(self.n)
        b_array.setall(True)
        return b_array

    def generate_zeros(self):
        b_array = bitarray(self.n)
        b_array.setall(False)
        return b_array

    def get_length(self, array):
        return len(array)

    def get_number_ones(self, array):
        return array.count(1)

    def get_complement(self, array, ones=None):
        return ~array

    def get_array(self, bool_array):
        return bitarray(bool_array.astype(int).tolist())

    def get_bool_array(self, array):
        return np.array(array.tolist(), dtype=bool)
