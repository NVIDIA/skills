// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Synthetic process excerpts for planning; no data files or executable workflow are provided.
process QC {
  script:
  """fastp -i reads_R1.fastq.gz -I reads_R2.fastq.gz -o clean_R1.fastq.gz -O clean_R2.fastq.gz"""
}
process ALIGN {
  script:
  """bwa mem reference.fa clean_R1.fastq.gz clean_R2.fastq.gz > aligned.sam"""
}
process SORT {
  script:
  """samtools sort -o sorted.bam aligned.sam"""
}
process CALL {
  script:
  """gatk HaplotypeCaller -R reference.fa -I sorted.bam -O calls.vcf.gz"""
}
